import {useState, useEffect} from 'react';
import {Trash2, FileText, Database, Loader2, Sun, Moon} from 'lucide-react';
import {fetchFiles, deleteFile, clearCollection} from '../api';
import {applyTheme, getInitialTheme} from '../theme/theme';

export default function SettingsPanel({onCollectionCleared}) {
    const [files, setFiles] = useState([]);
    const [clearing, setClearing] = useState(false);
    const [theme, setTheme] = useState(getInitialTheme());

    const load = () => fetchFiles().then(setFiles).catch(() => {
    });

    useEffect(() => {
        load();
    }, []);

    const handleDeleteFile = async (fileId) => {
        await deleteFile(fileId);
        load();
    };

    const handleClear = async () => {
        if (!confirm('This will delete ALL data from the vector database. Continue?')) return;

        setClearing(true);
        try {
            await clearCollection();
            setFiles([]);
            if (onCollectionCleared) onCollectionCleared();
        } catch {
        }
        setClearing(false);
    };

    return (
        <div className="p-4 space-y-4 bg-white text-gray-900 dark:bg-gray-950 dark:text-gray-100">
            <div>
                <h3 className="text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-2">
                    Theme
                </h3>

                <div className="flex gap-2">
                    <button
                        onClick={() => {
                            setTheme('light');
                            applyTheme('light');
                        }}
                        className={`flex items-center gap-2 px-3 py-2 rounded-lg text-xs border transition-colors ${
                            theme === 'light'
                                ? 'bg-gray-900 text-white border-gray-900'
                                : 'bg-white text-gray-600 border-gray-200 hover:bg-gray-50'
                        }`}
                    >
                        <Sun size={13}/>
                        Light
                    </button>

                    <button
                        onClick={() => {
                            setTheme('dark');
                            applyTheme('dark');
                        }}
                        className={`flex items-center gap-2 px-3 py-2 rounded-lg text-xs border transition-colors ${
                            theme === 'dark'
                                ? 'bg-white text-black border-white'
                                : 'bg-gray-900 text-gray-200 border-gray-700 hover:bg-gray-800'
                        }`}
                    >
                        <Moon size={13}/>
                        Dark
                    </button>
                </div>
            </div>

            <div>
                <h3 className="text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-2">
                    Files
                </h3>

                {files.length === 0 ? (
                    <p className="text-xs text-gray-400 dark:text-gray-500">No files uploaded</p>
                ) : (
                    <div className="space-y-1">
                        {files.map((f) => (
                            <div
                                key={f.file_id}
                                className="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-300 px-2 py-1.5 rounded hover:bg-gray-50 dark:hover:bg-gray-800"
                            >
                                <FileText size={13} className="text-gray-400 shrink-0"/>
                                <span className="truncate flex-1">{f.filename}</span>
                                <span className="text-gray-400 shrink-0">{f.chunk_count}c</span>

                                <button
                                    onClick={() => handleDeleteFile(f.file_id)}
                                    className="p-0.5 rounded hover:bg-gray-200 dark:hover:bg-gray-700"
                                >
                                    <Trash2 size={12} className="text-gray-400"/>
                                </button>
                            </div>
                        ))}
                    </div>
                )}
            </div>

            <div className="border-t border-gray-100 dark:border-gray-800 pt-4">
                <button
                    onClick={handleClear}
                    disabled={clearing}
                    className="flex items-center gap-2 text-xs text-red-600 hover:text-red-700 disabled:text-gray-400"
                >
                    {clearing ? <Loader2 size={13} className="animate-spin"/> : <Database size={13}/>}
                    Clear Database
                </button>
            </div>
        </div>
    );
}