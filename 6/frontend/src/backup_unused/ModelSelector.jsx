
export default function ModelSelector({ modelType, setModelType }) {
  return (
    <div className="flex flex-col gap-2">
      <label className="text-sm font-medium text-slate-700">
        Chọn mô hình
      </label>

      <select
        value={modelType}
        onChange={(e) => setModelType(e.target.value)}
        className="rounded-xl border border-slate-300 bg-white px-4 py-3 text-slate-800 outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
      >
        <option value="BiLSTM">BiLSTM</option>
        <option value="BiGRU">BiGRU</option>
      </select>
    </div>
  );
}