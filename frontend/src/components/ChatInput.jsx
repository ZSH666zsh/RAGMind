import {useState, useRef} from 'react';
import {Send} from 'lucide-react';
import InlineFileUpload from './InlineFileUpload';

export default function ChatInput({
                                      onSend,
                                      disabled,
                                      onUploaded,
                                      onUploadStateChange,
                                      sessionId,
                                  }) {
    const [text, setText] = useState('');
    const textareaRef = useRef(null);

    const handleSubmit = () => {
        const trimmed = text.trim();
        if (!trimmed || disabled) return;
        onSend(trimmed);
        setText('');
        if (textareaRef.current) textareaRef.current.style.height = 'auto';
    };

    return (
        <div className="border-t border-gray-200 bg-white px-4 py-3 dark:border-gray-800 dark:bg-gray-950">
            <div
                className="max-w-3xl mx-auto flex items-center gap-2 bg-gray-50 rounded-2xl border border-gray-200 px-3 py-2 dark:bg-gray-900 dark:border-gray-700">
                <input
                    ref={textareaRef}
                    value={text}
                    onChange={(e) => setText(e.target.value)}
                    onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                            e.preventDefault();
                            handleSubmit();
                        }
                    }}
                    onInput={(e) => {
                        const el = e.target;
                        el.style.height = '24px';
                        el.style.height = Math.min(el.scrollHeight, 200) + 'px';
                    }}
                    placeholder="请输入您要查询的事物..."
                    rows={1}
                    disabled={disabled}
                    className="flex-1 resize-none bg-transparent outline-none text-sm leading-6 text-gray-800 placeholder-gray-400 max-h-[200px] min-h-[24px] py-0 dark:text-gray-100 dark:placeholder-gray-500"
                />

                <InlineFileUpload
                    disabled={disabled}
                    onUploaded={onUploaded}
                    onUploadStateChange={onUploadStateChange}
                    fileType="resume"
                    sessionId={sessionId}
                />

                <button
                    onClick={handleSubmit}
                    disabled={disabled || !text.trim()}
                    className="p-2 rounded-lg bg-black text-white hover:bg-gray-800 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors shrink-0 dark:bg-white dark:text-black dark:hover:bg-gray-200"
                >
                    <Send size={16}/>
                </button>
            </div>
        </div>
    );
}