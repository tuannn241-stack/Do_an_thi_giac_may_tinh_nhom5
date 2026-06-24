
export default function UploadBox({ file, setFile }) {
  return (
    <div className="rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50 p-6 text-center">
      <input
        id="video-upload"
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => setFile(e.target.files[0])}
      />

      <label
        htmlFor="video-upload"
        className="inline-flex cursor-pointer items-center justify-center rounded-xl bg-blue-600 px-5 py-3 font-semibold text-white transition hover:bg-blue-700"
      >
        Chọn video
      </label>

      <p className="mt-4 text-sm text-slate-600">
        Hỗ trợ: mp4, avi, mov, mkv
      </p>

      {file && (
        <p className="mt-3 font-medium text-slate-800">
          Đã chọn: {file.name}
        </p>
      )}
    </div>
  );
}