import { useRef, useState } from 'react';
import { Paperclip, Loader2 } from 'lucide-react';
import { uploadFiles } from '../api';

export default function InlineFileUpload({
  disabled,
  onUploaded,
  onUploadStateChange,
  fileType = 'resume',
  sessionId = null,
}) {
  const inputRef = useRef(null);
  const [uploading, setUploading] = useState(false);

  const handleFiles = async (fileList) => {
    const pdfs = Array.from(fileList).filter((f) =>
      f.name.toLowerCase().endsWith('.pdf')
    );

    if (pdfs.length === 0) return;

    setUploading(true);
    onUploadStateChange?.({ uploading: true, results: [] });

    try {
      const res = await uploadFiles(pdfs, {
        fileType,
        sessionId,
      });

      const results = res.files || [];
      onUploadStateChange?.({ uploading: false, results });
      onUploaded?.();
    } catch (err) {
      onUploadStateChange?.({
        uploading: false,
        results: [
          {
            filename: 'Upload failed',
            status: 'error',
            detail: err.message,
          },
        ],
      });
    }

    setUploading(false);
    if (inputRef.current) inputRef.current.value = '';
  };

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept=".pdf"
        multiple
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />

      <button
        type="button"
        disabled={disabled || uploading}
        onClick={() => inputRef.current?.click()}
        className="p-2 rounded-lg text-gray-500 hover:bg-gray-200 disabled:text-gray-300 transition-colors shrink-0 dark:text-gray-300 dark:hover:bg-gray-800 dark:disabled:text-gray-600"
        title="Upload resume PDF"
      >
        {uploading ? <Loader2 size={16} className="animate-spin" /> : <Paperclip size={16} />}
      </button>
    </>
  );
}