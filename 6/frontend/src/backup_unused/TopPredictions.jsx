
export default function TopPredictions({ top3 }) {
  if (!top3 || top3.length === 0) return null;

  return (
    <div className="mt-5 rounded-2xl bg-slate-50 p-5">
      <h3 className="mb-3 text-lg font-bold text-slate-800">
        Top dự đoán
      </h3>

      <div className="space-y-3">
        {top3.map((item, index) => (
          <div key={index}>
            <div className="mb-1 flex justify-between text-sm font-medium">
              <span>
                {index + 1}. {item.label}
              </span>
              <span>{(item.score * 100).toFixed(2)}%</span>
            </div>

            <div className="h-2 rounded-full bg-slate-200">
              <div
                className="h-2 rounded-full bg-blue-600"
                style={{ width: `${item.score * 100}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
