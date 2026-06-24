
import TopPredictions from "./TopPredictions";

export default function ResultCard({ result }) {
  if (!result) return null;

  if (!result.success) {
    return (
      <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-red-700">
        <h3 className="font-bold">Lỗi</h3>
        <p>{result.error}</p>
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-emerald-200 bg-white p-6 shadow-sm">
      <p className="text-sm font-medium text-slate-500">
        Kết quả nhận diện
      </p>

      <h2 className="mt-2 text-4xl font-extrabold text-emerald-600">
        {result.label}
      </h2>

      <div className="mt-4 grid grid-cols-2 gap-4 text-sm">
        <div className="rounded-xl bg-slate-50 p-4">
          <p className="text-slate-500">Confidence</p>
          <p className="text-xl font-bold text-slate-800">
            {(result.confidence * 100).toFixed(2)}%
          </p>
        </div>

        <div className="rounded-xl bg-slate-50 p-4">
          <p className="text-slate-500">Sequence length</p>
          <p className="text-xl font-bold text-slate-800">
            {result.seq_len}
          </p>
        </div>
      </div>

      <TopPredictions top3={result.top3} />
    </div>
  );
}