import {useState, useEffect, useRef, useCallback} from 'react';
import {Settings, ChevronLeft} from 'lucide-react';

import Sidebar from './components/Sidebar';
import ChatMessages from './components/ChatMessages';
import ChatInput from './components/ChatInput';
import SettingsPanel from './components/SettingsPanel';
import UploadStatusPanel from './components/UploadStatusPanel';

import {
    fetchSessions,
    fetchHistory,
    deleteSession,
    streamChat,
} from './api';

export default function App() {
    const [sessions, setSessions] = useState([]);
    const [currentId, setCurrentId] = useState(null);
    const [messages, setMessages] = useState([]);
    const [loading, setLoading] = useState(false);
    const [panel, setPanel] = useState(null);

    const [uploadState, setUploadState] = useState({
        uploading: false,
        results: [],
    });

    const cancelRef = useRef(null);

    const loadSessions = useCallback(async (autoSelectLatest = false) => {
        try {
            const data = await fetchSessions();
            setSessions(data);

            if (autoSelectLatest && data.length > 0) {
                const latest = data[0];
                await selectSession(latest.session_id);
            }
        } catch {
        }
    }, []);

    const loadHistoryById = async (id) => {
        setCurrentId(id);
        setPanel(null);

        try {
            const data = await fetchHistory(id);
            setMessages(
                (data.messages || []).map((m) => ({
                    ...m,
                    citations: m.citations || [],
                    finalized: true,
                }))
            );
        } catch {
            setMessages([]);
        }
    };

    useEffect(() => {
        const init = async () => {
            try {
                const data = await fetchSessions();
                setSessions(data);

                if (data.length > 0) {
                    await loadHistoryById(data[0].session_id);
                }
            } catch {
            }
        };

        init();
    }, []);

    const selectSession = async (id) => {
        await loadHistoryById(id);
    };

    const newChat = () => {
        setCurrentId(null);
        setMessages([]);
        setPanel(null);
    };

    const handleDelete = async (id) => {
        await deleteSession(id);

        if (currentId === id) {
            newChat();
        }

        loadSessions();
    };

    const handleSend = (query) => {
        if (cancelRef.current) {
            cancelRef.current();
        }

        setMessages((prev) => [
            ...prev,
            {
                role: 'user',
                content: query,
            },
        ]);

        setLoading(true);

        let sessionId = currentId;
        let answer = '';
        let citations = [];

        // 用户在输入框输入问题后，点击发送按钮触发 handleSend 函数，然后调用 streamChat 向后端发送请求。
        const cancel = streamChat(query, sessionId, (evt) => {
            switch (evt.type) {
                case 'session_id':
                    sessionId = evt.data;
                    setCurrentId(evt.data);
                    break;

                case 'answer':
                    answer = evt.data;

                    setMessages((prev) => {
                        const last = prev[prev.length - 1];

                        if (last && last.role === 'assistant' && !last.finalized) {
                            return prev.slice(0, -1).concat({
                                ...last,
                                content: answer,
                            });
                        }

                        return [
                            ...prev,
                            {
                                role: 'assistant',
                                content: answer,
                                citations: [],
                                finalized: false,
                            },
                        ];
                    });
                    break;

                case 'citations':
                    citations = evt.data;

                    setMessages((prev) =>
                        prev.map((m, i) =>
                            i === prev.length - 1 && m.role === 'assistant'
                                ? {
                                    ...m,
                                    citations,
                                    finalized: true,
                                }
                                : m
                        )
                    );
                    break;

                case 'done':
                    setLoading(false);
                    loadSessions();
                    break;

                case 'error':
                    setMessages((prev) => [
                        ...prev,
                        {
                            role: 'assistant',
                            content: `Error: ${evt.data}`,
                            citations: [],
                            finalized: true,
                        },
                    ]);
                    setLoading(false);
                    break;

                default:
                    break;
            }
        });

        cancelRef.current = cancel;
    };

    const togglePanel = (name) => {
        setPanel((prev) => (prev === name ? null : name));
    };

    return (
        <div className="flex h-screen bg-white text-gray-900 dark:bg-gray-950 dark:text-gray-100">
            <Sidebar
                sessions={sessions}
                currentId={currentId}
                onSelect={selectSession}
                onNew={newChat}
                onDelete={handleDelete}
            />

            <div className="flex-1 flex flex-col min-w-0">
                <header
                    className="flex items-center justify-between px-4 py-2.5 border-b border-gray-200 bg-white dark:border-gray-800 dark:bg-gray-950">
                    <h1 className="text-sm font-medium text-gray-700 dark:text-gray-200">
                        Scholar RAG
                    </h1>

                    <div className="flex items-center gap-1">
                        <button
                            onClick={() => togglePanel('settings')}
                            className={`p-2 rounded-lg transition-colors ${
                                panel === 'settings'
                                    ? 'bg-gray-100 dark:bg-gray-800'
                                    : 'hover:bg-gray-50 dark:hover:bg-gray-800'
                            }`}
                            title="Settings"
                        >
                            <Settings size={16} className="text-gray-500 dark:text-gray-300"/>
                        </button>
                    </div>
                </header>

                <div className="flex flex-1 overflow-hidden">
                    <div className="flex flex-col flex-1 min-w-0">
                        <ChatMessages
                            messages={messages}
                            loading={loading}
                        />

                        <ChatInput
                            onSend={handleSend}
                            disabled={loading}
                            onUploaded={loadSessions}
                            onUploadStateChange={setUploadState}
                            sessionId={currentId}
                        />
                    </div>

                    <UploadStatusPanel
                        uploading={uploadState.uploading}
                        results={uploadState.results}
                    />

                    {panel === 'settings' && (
                        <div
                            className="w-72 border-l border-gray-200 bg-white overflow-y-auto dark:border-gray-800 dark:bg-gray-950">
                            <div
                                className="flex items-center justify-between px-4 py-2.5 border-b border-gray-100 dark:border-gray-800">
                <span className="text-xs font-medium text-gray-500 uppercase tracking-wider dark:text-gray-400">
                  Settings
                </span>

                                <button
                                    onClick={() => setPanel(null)}
                                    className="p-1 rounded hover:bg-gray-100 dark:hover:bg-gray-800"
                                >
                                    <ChevronLeft size={14} className="text-gray-400"/>
                                </button>
                            </div>

                            <SettingsPanel onCollectionCleared={loadSessions}/>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}