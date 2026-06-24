import { useEffect, useRef, useState } from "react";
import { predictVideo, predictFrame, resetRealtime } from "../api/client";

export default function VideoPredict() {
  const [modelType, setModelType] = useState("BiLSTM");
  const [file, setFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [result, setResult] = useState(null);
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);

  // ✅ Câu realtime do backend trả về
  const [sentenceTokens, setSentenceTokens] = useState([]);

  const cameraVideoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const realtimeTimerRef = useRef(null);
  const realtimeBusyRef = useRef(false);

  const [cameraOn, setCameraOn] = useState(false);
  const [sessionId] = useState(() => crypto.randomUUID());

  const stopCamera = () => {
    if (realtimeTimerRef.current) {
      clearInterval(realtimeTimerRef.current);
      realtimeTimerRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    realtimeBusyRef.current = false;
    setCameraOn(false);
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  const captureAndPredictFrame = async () => {
    if (realtimeBusyRef.current) return;
    if (!cameraVideoRef.current || !canvasRef.current) return;

    const video = cameraVideoRef.current;
    const canvas = canvasRef.current;

    if (video.videoWidth === 0 || video.videoHeight === 0) return;

    realtimeBusyRef.current = true;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");

    ctx.save();
    ctx.scale(-1, 1);
    ctx.drawImage(video, -canvas.width, 0, canvas.width, canvas.height);
    ctx.restore();

    canvas.toBlob(
      async (blob) => {
        if (!blob) {
          realtimeBusyRef.current = false;
          return;
        }

        try {
          const data = await predictFrame(blob, modelType, sessionId);

          if (!data.success) {
            setMessage(data.error || "Không nhận diện được frame.");
            return;
          }

          // ✅ Backend trả câu hiện tại
          if (Array.isArray(data.sentence)) {
            setSentenceTokens(data.sentence);
          }

          // ✅ Backend đang ở trạng thái idle/collecting, chưa chốt ký hiệu
          if (!data.ready) {
            setMessage(data.message || "Đang xử lý realtime...");
            return;
          }

          // ✅ Backend đã predict xong một segment
          if (data.ready && data.label) {
            setResult({
              success: true,
              label: data.label,
              confidence: data.confidence,
              top3: data.top3,
              seq_len: data.seq_len || data.buffer_len,
              event: data.event,
              commit_reason: data.commit_reason,
            });

            if (data.event) {
              setMessage("");
            } else if (data.commit_reason === "duplicate_consecutive") {
              setMessage(`Bỏ qua từ lặp liên tiếp: ${data.label}`);
            } else if (data.commit_reason === "confidence_low") {
              setMessage(`Độ tin cậy thấp, chưa thêm vào câu: ${data.label}`);
            } else if (data.commit_reason === "cooldown") {
              setMessage("Đang cooldown, chưa thêm từ mới.");
            } else {
              setMessage("");
            }
          }
        } catch (error) {
          console.error(error);
          setMessage("Không gọi được backend realtime.");
        } finally {
          realtimeBusyRef.current = false;
        }
      },
      "image/jpeg",
      0.8
    );
  };

  const startCamera = async () => {
    setMessage("");
    setResult(null);
    setFile(null);
    setVideoUrl("");
    setSentenceTokens([]);

    try {
      await resetRealtime(sessionId);

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: 640,
          height: 480,
        },
        audio: false,
      });

      streamRef.current = stream;

      // ✅ render video tag trước
      setCameraOn(true);

      // ✅ chờ DOM mount
      setTimeout(() => {
        const video = cameraVideoRef.current;

        if (!video) {
          console.log("❌ videoRef null");
          return;
        }

        video.srcObject = stream;

        video.onloadedmetadata = () => {
          video
            .play()
            .then(() => console.log("✅ Camera OK"))
            .catch((err) => console.error("❌ Play error:", err));
        };
      }, 300);

      realtimeTimerRef.current = setInterval(() => {
        captureAndPredictFrame();
      }, 300);
    } catch (error) {
      console.error("Camera error:", error);
      setMessage("Không mở được camera.");
    }
  };

  const handleChooseFile = (event) => {
    stopCamera();

    const selectedFile = event.target.files?.[0];

    setResult(null);
    setMessage("");
    setSentenceTokens([]);

    if (!selectedFile) {
      setFile(null);
      setVideoUrl("");
      return;
    }

    setFile(selectedFile);
    setVideoUrl(URL.createObjectURL(selectedFile));
  };

  const handlePredict = async () => {
    setMessage("");
    setResult(null);
    setSentenceTokens([]);

    if (!file) {
      setMessage("Vui lòng chọn video trước khi nhận diện.");
      return;
    }

    stopCamera();
    setLoading(true);

    try {
      const data = await predictVideo(file, modelType);

      if (!data.success) {
        setMessage(data.error || "Không thể nhận diện video.");
        setResult(null);
      } else {
        setResult(data);
      }
    } catch (error) {
      console.error(error);
      setMessage("Không gọi được backend. Hãy kiểm tra FastAPI đã chạy chưa.");
    } finally {
      setLoading(false);
    }
  };

  const handleClear = async () => {
    stopCamera();

    setFile(null);
    setVideoUrl("");
    setResult(null);
    setMessage("");
    setSentenceTokens([]);

    try {
      await resetRealtime(sessionId);
    } catch (error) {
      console.warn("Không reset được realtime session:", error);
    }
  };

  const handleClearSentence = async () => {
    setSentenceTokens([]);
    setResult(null);
    setMessage("Đã xóa câu realtime.");

    try {
      await resetRealtime(sessionId);
    } catch (error) {
      console.warn("Không reset được realtime session:", error);
    }
  };

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-2xl font-bold text-blue-600">
              Sign Language Translator
            </h1>

            <p className="text-sm text-slate-500">
              Dịch video ngôn ngữ ký hiệu sang văn bản
            </p>
          </div>

          <div className="rounded-full bg-blue-50 px-4 py-2 text-sm font-semibold text-blue-700">
            Model: {modelType}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-8">
        <div className="mb-5 flex flex-wrap items-center gap-3">
          <select
            value={modelType}
            onChange={(event) => setModelType(event.target.value)}
            className="rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm font-semibold outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
          >
            <option value="BiLSTM">BiLSTM</option>
            <option value="BiGRU">BiGRU</option>
          </select>

          <button
            onClick={handlePredict}
            disabled={loading || cameraOn}
            className="rounded-xl bg-blue-600 px-6 py-3 text-sm font-bold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {loading ? "Đang nhận diện..." : "Nhận diện video"}
          </button>

          {!cameraOn ? (
            <button
              onClick={startCamera}
              className="rounded-xl bg-emerald-600 px-6 py-3 text-sm font-bold text-white transition hover:bg-emerald-700"
            >
              Bật camera
            </button>
          ) : (
            <button
              onClick={stopCamera}
              className="rounded-xl bg-red-600 px-6 py-3 text-sm font-bold text-white transition hover:bg-red-700"
            >
              Tắt camera
            </button>
          )}

          <button
            onClick={handleClear}
            className="rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-bold text-slate-700 transition hover:bg-slate-100"
          >
            Xóa
          </button>

          <button
            onClick={handleClearSentence}
            className="rounded-xl border border-blue-300 bg-white px-6 py-3 text-sm font-bold text-blue-700 transition hover:bg-blue-50"
          >
            Xóa câu
          </button>
        </div>

        <section className="grid overflow-hidden rounded-3xl border border-slate-200 bg-white shadow-sm lg:grid-cols-2">
          <div className="min-h-[520px] border-b border-slate-200 p-6 lg:border-b-0 lg:border-r">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                Video ký hiệu
              </h2>

              {file && !cameraOn && (
                <span className="max-w-[260px] truncate rounded-full bg-slate-100 px-3 py-1 text-xs text-slate-600">
                  {file.name}
                </span>
              )}

              {cameraOn && (
                <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-700">
                  Realtime camera
                </span>
              )}
            </div>

            {cameraOn ? (
              <div className="relative">
                <video
                  ref={cameraVideoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ transform: "scaleX(-1)" }}
                  className="h-[380px] w-full rounded-2xl bg-black object-contain"
                />

                {result?.success && (
                  <div className="absolute bottom-4 left-4 rounded-xl bg-black/70 px-4 py-2 text-lg font-bold text-white">
                    {result.label} ({(result.confidence * 100).toFixed(1)}%)
                  </div>
                )}

                <canvas ref={canvasRef} className="hidden" />

                <div className="mt-2 rounded-xl bg-emerald-50 px-4 py-2 text-sm font-semibold text-emerald-700">
                  Camera realtime đang chạy...
                </div>
              </div>
            ) : !videoUrl ? (
              <label className="flex h-[380px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50 text-center transition hover:border-blue-400 hover:bg-blue-50">
                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={handleChooseFile}
                />

                <div className="mb-4 rounded-full bg-blue-100 p-5 text-blue-600">
                  <svg
                    xmlns="http://www.w3.org/2000/svg"
                    className="h-10 w-10"
                    fill="none"
                    viewBox="0 0 24 24"
                    stroke="currentColor"
                    strokeWidth="1.8"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M4 6h9a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V8a2 2 0 012-2z"
                    />
                  </svg>
                </div>

                <p className="text-lg font-bold text-slate-700">
                  Chọn hoặc thả video vào đây
                </p>

                <p className="mt-2 text-sm text-slate-500">
                  Hỗ trợ: mp4, avi, mov, mkv
                </p>
              </label>
            ) : (
              <div className="space-y-4">
                <video
                  src={videoUrl}
                  controls
                  className="h-[380px] w-full rounded-2xl bg-black object-contain"
                />

                <label className="inline-flex cursor-pointer rounded-xl border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-100">
                  Đổi video
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    onChange={handleChooseFile}
                  />
                </label>
              </div>
            )}

            {message && (
              <div className="mt-4 rounded-xl bg-red-50 px-4 py-3 text-sm font-medium text-red-700">
                {message}
              </div>
            )}
          </div>

          <div className="min-h-[520px] p-6">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="text-sm font-bold uppercase tracking-wide text-slate-500">
                Văn bản nhận diện
              </h2>

              {result?.success && (
                <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-bold text-emerald-700">
                  Confidence {(result.confidence * 100).toFixed(2)}%
                </span>
              )}
            </div>

            <div className="mb-5 rounded-2xl border border-blue-100 bg-blue-50 p-4">
              <p className="text-xs font-bold uppercase tracking-wide text-blue-500">
                Câu realtime
              </p>

              <p className="mt-2 min-h-[48px] text-2xl font-extrabold text-blue-800">
                {sentenceTokens.length > 0
                  ? sentenceTokens.join(" ")
                  : "Câu sẽ được tạo ở đây..."}
              </p>
            </div>

            {!result && !loading && (
              <div className="flex h-[260px] items-center justify-center rounded-2xl bg-slate-50 text-center">
                <div>
                  <p className="text-2xl font-bold text-slate-400">
                    Kết quả sẽ hiển thị ở đây
                  </p>

                  <p className="mt-2 text-sm text-slate-400">
                    Chọn video hoặc bật camera để bắt đầu
                  </p>
                </div>
              </div>
            )}

            {loading && (
              <div className="flex h-[260px] items-center justify-center rounded-2xl bg-slate-50">
                <div className="text-center">
                  <div className="mx-auto mb-4 h-10 w-10 animate-spin rounded-full border-4 border-blue-200 border-t-blue-600" />

                  <p className="font-semibold text-slate-600">
                    Đang phân tích video...
                  </p>
                </div>
              </div>
            )}

            {result?.success && !loading && (
              <div>
                <div className="rounded-2xl bg-blue-50 p-6">
                  <p className="text-sm font-semibold text-blue-600">
                    {cameraOn ? "Kết quả realtime" : "Kết quả cuối cùng"}
                  </p>

                  <p className="mt-3 text-5xl font-extrabold text-blue-700">
                    {result.label}
                  </p>

                  <div className="mt-5 grid grid-cols-2 gap-4">
                    <div className="rounded-xl bg-white p-4">
                      <p className="text-xs font-semibold uppercase text-slate-400">
                        Confidence
                      </p>

                      <p className="mt-1 text-2xl font-bold text-slate-800">
                        {(result.confidence * 100).toFixed(2)}%
                      </p>
                    </div>

                    <div className="rounded-xl bg-white p-4">
                      <p className="text-xs font-semibold uppercase text-slate-400">
                        Seq length
                      </p>

                      <p className="mt-1 text-2xl font-bold text-slate-800">
                        {result.seq_len}
                      </p>
                    </div>
                  </div>
                </div>

                {result.top3 && result.top3.length > 0 && (
                  <div className="mt-6">
                    <h3 className="mb-3 text-sm font-bold uppercase tracking-wide text-slate-500">
                      Top dự đoán
                    </h3>

                    <div className="space-y-3">
                      {result.top3.map((item, index) => (
                        <div
                          key={index}
                          className="rounded-xl border border-slate-200 bg-white p-4"
                        >
                          <div className="mb-2 flex justify-between text-sm font-semibold">
                            <span>
                              {index + 1}. {item.label}
                            </span>

                            <span>{(item.score * 100).toFixed(2)}%</span>
                          </div>

                          <div className="h-2 rounded-full bg-slate-200">
                            <div
                              className="h-2 rounded-full bg-blue-600"
                              style={{
                                width: `${Math.max(2, item.score * 100)}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}