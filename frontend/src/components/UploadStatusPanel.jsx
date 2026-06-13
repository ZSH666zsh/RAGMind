import { FileText, Loader2 } from 'lucide-react';

export default function UploadStatusPanel({ uploading, results }) {
  if (!uploading && (!results || results.length === 0)) return null;

  return (
    <div className="w-72 border-l border-gray-200 bg-white p-4 dark:border-gray-800 dark:bg-gray-950">
      <h3 className="text-xs font-medium text-gray-500 uppercase mb-3">
        Upload
      </h3>

      {uploading && (
        <div className="flex items-center gap-2 text-sm text-gray-500">
          <Loader2 size={16} className="animate-spin" />
          Processing files...
        </div>
      )}

      <div className="space-y-2">
        {results?.map((r, i) => (
          <div
            key={i}
            className={`flex items-center gap-2 text-xs px-3 py-2 rounded-lg ${
              r.status === 'ok'
                ? 'bg-green-50 text-green-700'
                : 'bg-red-50 text-red-700'
            }`}
          >
            <FileText size={13} />
            <span className="truncate flex-1">{r.filename}</span>
            <span>{r.status === 'ok' ? `${r.chunk_count} chunks` : r.detail}</span>
          </div>
        ))}
      </div>
    </div>
  );
}