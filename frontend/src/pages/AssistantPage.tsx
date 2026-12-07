import React, { useEffect, useRef, useState } from 'react'
import { motion } from 'framer-motion'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  Bot,
  Check,
  ChevronDown,
  ChevronUp,
  Code2,
  Copy,
  Database,
  FileText,
  FlaskConical,
  Plus,
  RefreshCw,
  RotateCw,
  ScanSearch,
  Send,
  Sparkles,
  X,
} from 'lucide-react'
import { useApp } from '../context/AppContext'
import { tFor } from '../i18n/translations'
import type { ChatMessage } from '../types/candle'
import { decisionBadgeInfo, formatPctClean } from '../utils/decisionUi'

const PROMPT_CARDS = {
  en: [
    {
      catKey: 'scan' as const,
      icon: ScanSearch,
      title: 'Why was my egg classified this way?',
      prompt: 'Why was this egg classified this way, and what are the limitations?',
    },
    {
      catKey: 'fertility' as const,
      icon: FlaskConical,
      title: 'What causes egg infertility?',
      prompt: 'What are the possible biological causes of chicken egg infertility?',
    },
    {
      catKey: 'science' as const,
      icon: BookOpen,
      title: 'Infertility vs early embryonic mortality',
      prompt: 'What is the difference between true infertility and early embryonic mortality?',
    },
    {
      catKey: 'system' as const,
      icon: Database,
      title: 'Dataset size & model limitations',
      prompt: 'How many images are in the dataset, and what are the model limitations?',
    },
  ],
  ar: [
    {
      catKey: 'scan' as const,
      icon: ScanSearch,
      title: 'ليه البيضة دي مصنفة بالنتيجة دي؟',
      prompt: 'ليه البيضة دي مصنفة بالنتيجة دي؟ وإيه حدود النتيجة والثقة؟',
    },
    {
      catKey: 'fertility' as const,
      icon: FlaskConical,
      title: 'إيه أسباب عدم إخصاب البيض؟',
      prompt: 'إيه أسباب عدم إخصاب بيض الدجاج؟',
    },
    {
      catKey: 'science' as const,
      icon: BookOpen,
      title: 'الفرق بين عدم الإخصاب وموت الجنين',
      prompt: 'إيه الفرق بين عدم الإخصاب وموت الجنين المبكر؟',
    },
    {
      catKey: 'system' as const,
      icon: Database,
      title: 'عندنا كام صورة في الداتا؟',
      prompt: 'عندنا كام صورة في الداتا وإيه الفرق بين الأصلية والمنظفة؟',
    },
  ],
}

export const AssistantPage: React.FC = () => {
  const {
    lang,
    scans,
    activeScan,
    setActiveScanId,
    messages,
    chatBusy,
    thinkingStage,
    sendChatMessage,
    regenerateAssistantMessage,
    resetChat,
    setWorkspace,
  } = useApp()
  const t = tFor(lang)

  const [draft, setDraft] = useState('')
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [openEvidence, setOpenEvidence] = useState<Record<string, boolean>>({})
  const [openTechnical, setOpenTechnical] = useState<Record<string, boolean>>({})

  const scrollContainerRef = useRef<HTMLDivElement | null>(null)
  const endRef = useRef<HTMLDivElement | null>(null)
  const textareaRef = useRef<HTMLTextAreaElement | null>(null)
  const nearBottomRef = useRef(true)

  const handleScroll = () => {
    const el = scrollContainerRef.current
    if (!el) return
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight
    nearBottomRef.current = distance < 140
  }

  useEffect(() => {
    if (nearBottomRef.current) {
      endRef.current?.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages, chatBusy])

  useEffect(() => {
    const ta = textareaRef.current
    if (!ta) return
    ta.style.height = 'auto'
    ta.style.height = `${Math.min(ta.scrollHeight, 140)}px`
  }, [draft])

  const submitText = async (textToSend?: string) => {
    const payload = textToSend ?? draft
    if (!payload.trim() || chatBusy) return
    nearBottomRef.current = true
    if (textToSend === undefined) {
      setDraft('')
    }
    await sendChatMessage(payload)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    await submitText()
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      void submitText()
    }
  }

  const copyMessage = async (m: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(m.content)
      setCopiedId(m.id)
      window.setTimeout(() => setCopiedId(null), 1800)
    } catch {
      // clipboard blocked
    }
  }

  const retryLast = async (idx: number) => {
    const prevUser = [...messages.slice(0, idx)].reverse().find((m) => m.role === 'user')
    if (prevUser) {
      nearBottomRef.current = true
      await sendChatMessage(prevUser.content)
    }
  }

  const cards = PROMPT_CARDS[lang]

  return (
    <div className="mx-auto flex h-[calc(100vh-8.5rem)] max-w-5xl flex-col gap-3.5">
      {/* Compact Top Bar: Active Scan Context + Scan Studio link + New Conversation */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5">
        <div className="flex min-w-0 flex-1 items-center gap-3">
          {activeScan ? (
            <>
              <img
                src={`data:image/jpeg;base64,${activeScan.annotated_image_b64}`}
                alt={activeScan.file_name}
                className="h-9 w-9 shrink-0 rounded-lg object-cover"
              />
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2 text-xs font-semibold">
                  <span className={`rounded-full px-2.5 py-0.5 text-[11px] ${decisionBadgeInfo(activeScan.decision_status, lang).cls}`}>
                    {decisionBadgeInfo(activeScan.decision_status, lang).label}
                  </span>
                  {activeScan.confidence != null && (
                    <span className="tabular-nums text-[var(--accent-teal)]">
                      {formatPctClean(activeScan.confidence)}
                    </span>
                  )}
                  <span className="rounded-md bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)]">
                    {activeScan.mock ? t.common.mockMode : t.common.realMode}
                  </span>
                </div>
                <div className="truncate text-[11px] text-[var(--text-secondary)]">
                  {activeScan.file_name}
                  {activeScan.provisional_prediction ? ` • ${activeScan.provisional_prediction}` : ''}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setActiveScanId(null)}
                className="rounded-lg p-1 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                title={t.assistant.clearScanContext}
                aria-label={t.assistant.clearScanContext}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </>
          ) : (
            <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
              <ScanSearch className="h-4 w-4 text-[var(--accent-amber)]" />
              <span>{t.assistant.noActiveScan}</span>
              <button
                type="button"
                onClick={() => setWorkspace('scan')}
                className="font-medium text-[var(--accent-teal)] hover:underline"
              >
                ({t.common.startScan})
              </button>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {scans.length > 0 && (
            <>
              <select
                value={activeScan?.scan_id ?? ''}
                onChange={(e) => setActiveScanId(e.target.value || null)}
                aria-label={t.assistant.selectScan}
                className="max-w-[190px] truncate rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-xs text-[var(--text-primary)]"
              >
                <option value="">{t.assistant.noActiveScan}</option>
                {scans.map((s) => (
                  <option key={s.scan_id} value={s.scan_id}>
                    {s.file_name} — {s.detected ? `${s.prediction} (${formatPctClean(s.confidence)})` : 'No Egg'}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setWorkspace('scan')}
                className="inline-flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
              >
                <ArrowLeft className="h-3 w-3" />
                <span>{t.assistant.backToScan}</span>
              </button>
            </>
          )}
          <button
            type="button"
            data-testid="new-chat-btn"
            onClick={() => void resetChat()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium hover:bg-[var(--bg-elevated)]"
          >
            <Plus className="h-3.5 w-3.5" />
            {t.assistant.newChat}
          </button>
        </div>
      </div>

      {/* Main Message Area */}
      <div
        ref={scrollContainerRef}
        onScroll={handleScroll}
        className="flex-1 overflow-y-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 sm:p-6"
      >
        {messages.length === 0 ? (
          <div className="mx-auto flex max-w-3xl flex-col items-center justify-center py-8 text-center">
            <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--accent-amber)]">
              <Sparkles className="h-6 w-6" />
            </div>
            <h3 className="text-xl font-bold tracking-tight sm:text-2xl">{t.assistant.welcomeTitle}</h3>
            <p className="mt-2 max-w-xl text-sm leading-relaxed text-[var(--text-secondary)]">
              {t.assistant.welcomeBody}
            </p>

            <div className="mt-8 grid w-full gap-3 sm:grid-cols-2">
              {cards.map((card) => {
                const Icon = card.icon
                return (
                  <button
                    key={card.title}
                    type="button"
                    onClick={() => void submitText(card.prompt)}
                    className="group rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] p-4 text-start transition hover:border-[var(--accent-amber)]/60 hover:bg-[var(--bg-elevated)]"
                  >
                    <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--accent-teal)]">
                      <Icon className="h-3.5 w-3.5" />
                      <span>{t.assistant.promptCategories[card.catKey]}</span>
                    </div>
                    <div className="mt-1.5 text-sm font-medium text-[var(--text-primary)]">{card.title}</div>
                  </button>
                )
              })}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-3xl space-y-5">
            {messages.map((m, idx) => {
              const isUser = m.role === 'user'
              const isLastAssistant = !isUser && idx === messages.length - 1
              const hasSources = (m.structured_sources?.length ?? 0) > 0 || (m.sources?.length ?? 0) > 0
              const hasTech = Boolean(m.intent || m.provider_status || m.technical_details)
              const evOpen = !!openEvidence[m.id]
              const techOpen = !!openTechnical[m.id]
              const suggestions = m.follow_up_suggestions ?? []

              return (
                <div key={m.id} className="space-y-2.5">
                  <motion.div
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.18 }}
                    className={`flex gap-3 ${isUser ? 'justify-end' : 'justify-start'}`}
                  >
                    {!isUser && (
                      <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--accent-amber)]">
                        <Bot className="h-4 w-4" />
                      </div>
                    )}

                    <div
                      data-testid={isUser ? 'user-message' : 'assistant-message'}
                      className={`max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                        isUser
                          ? 'bg-[var(--accent-amber)]/15 text-[var(--text-primary)] ring-1 ring-[var(--accent-amber)]/35 whitespace-pre-wrap'
                          : m.error
                            ? 'border border-[var(--semantic-error)]/40 bg-[var(--semantic-error)]/10 text-[var(--text-primary)]'
                            : 'border border-[var(--border-subtle)] bg-[var(--bg-secondary)] text-[var(--text-primary)]'
                      }`}
                    >
                      <div className="bidi-auto markdown-body">
                        {isUser ? m.content : <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>}
                      </div>

                      {!isUser && (
                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)]/70 pt-2 text-[11px] text-[var(--text-secondary)]">
                          <div className="flex flex-wrap items-center gap-1.5">
                            {hasSources && (
                              <button
                                type="button"
                                onClick={() => setOpenEvidence((p) => ({ ...p, [m.id]: !p[m.id] }))}
                                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                              >
                                <FileText className="h-3 w-3 text-[var(--accent-teal)]" />
                                <span>
                                  {(m.structured_sources?.length || m.sources?.length || 0)} {t.assistant.sourcesTitle}
                                </span>
                                {evOpen ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                              </button>
                            )}
                            {hasTech && (
                              <button
                                type="button"
                                data-testid={`tech-toggle-${m.id}`}
                                onClick={() => setOpenTechnical((p) => ({ ...p, [m.id]: !p[m.id] }))}
                                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                              >
                                <Code2 className="h-3 w-3" />
                                <span>{techOpen ? t.assistant.hideTechnicalDetails : t.assistant.technicalDetails}</span>
                                {techOpen ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                              </button>
                            )}
                          </div>

                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              onClick={() => void copyMessage(m)}
                              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
                            >
                              {copiedId === m.id ? <Check className="h-3 w-3 text-[var(--semantic-success)]" /> : <Copy className="h-3 w-3" />}
                              <span>{copiedId === m.id ? t.assistant.copied : t.assistant.copy}</span>
                            </button>
                            {!m.error ? (
                              <button
                                type="button"
                                data-testid={`regen-btn-${m.id}`}
                                disabled={chatBusy}
                                onClick={() => void regenerateAssistantMessage(m.id)}
                                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)] disabled:opacity-40"
                              >
                                <RotateCw className="h-3 w-3" />
                                <span>{t.assistant.regenerate}</span>
                              </button>
                            ) : (
                              <button
                                type="button"
                                disabled={chatBusy}
                                onClick={() => void retryLast(idx)}
                                className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[var(--accent-amber)] hover:bg-[var(--bg-elevated)]"
                              >
                                <RefreshCw className="h-3 w-3" />
                                <span>{t.assistant.retry}</span>
                              </button>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Collapsible Technical Details Panel */}
                      {!isUser && techOpen && hasTech && (
                        <div className="mt-2.5 space-y-1.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-[11px] text-[var(--text-secondary)]">
                          <div className="flex flex-wrap gap-2 font-mono-tech">
                            {m.intent && <span>intent: {m.intent}</span>}
                            {m.provider_status && <span>• provider: {m.provider_status}</span>}
                            {m.retrieval_mode && <span>• rag: {m.retrieval_mode}</span>}
                            {m.response_time_ms != null && <span>• {m.response_time_ms.toFixed(0)} ms</span>}
                          </div>
                          {m.technical_details?.scan && (
                            <div className="flex flex-wrap gap-2 font-mono-tech text-[10px]">
                              <span>scan: {m.technical_details.scan.scan_id}</span>
                              {m.technical_details.scan.model_version && <span>• model: {m.technical_details.scan.model_version}</span>}
                              <span>• status: {m.technical_details.scan.decision_status}</span>
                              <span>• raw_class: {m.technical_details.scan.raw_class_id ?? '—'}</span>
                              <span>• conf: {m.technical_details.scan.confidence ?? '—'}</span>
                            </div>
                          )}
                          {m.warnings && m.warnings.length > 0 && (
                            <div className="flex items-center gap-1.5 text-[10px] text-[var(--semantic-warning)] font-mono-tech">
                              <AlertTriangle className="h-3 w-3 shrink-0" />
                              <span>{m.warnings.join(', ')}</span>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Collapsible Evidence Cards */}
                      {!isUser && evOpen && hasSources && (
                        <div className="mt-2.5 space-y-2 border-t border-[var(--border-subtle)]/70 pt-2.5">
                          {m.structured_sources && m.structured_sources.length > 0
                            ? m.structured_sources.map((src) => (
                                <div
                                  key={`${m.id}_${src.index}`}
                                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5 text-xs"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="font-semibold text-[var(--text-primary)]">
                                      [{src.index}] {src.title}
                                    </span>
                                    <span className="shrink-0 rounded-md bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] text-[var(--accent-teal)]">
                                      {src.source_type === 'project_doc' ? 'Project Doc' : 'Research Paper'}
                                    </span>
                                  </div>
                                  {(src.authors || src.year || src.doi_or_url) && (
                                    <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                                      {[src.authors, src.year, src.doi_or_url].filter(Boolean).join(' • ')}
                                    </div>
                                  )}
                                </div>
                              ))
                            : m.sources?.map((s, i) => (
                                <div
                                  key={`${m.id}_s_${i}`}
                                  className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-secondary)]"
                                >
                                  {s}
                                </div>
                              ))}
                        </div>
                      )}
                    </div>
                  </motion.div>

                  {/* Dynamic Contextual Follow-Up Chips below latest assistant answer */}
                  {isLastAssistant && !chatBusy && suggestions.length > 0 && (
                    <div className="ps-11 flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] text-[var(--text-secondary)] me-1">
                        {t.assistant.suggestedFollowups}:
                      </span>
                      {suggestions.map((q) => (
                        <button
                          key={q}
                          type="button"
                          data-testid="followup-chip"
                          onClick={() => void submitText(q)}
                          className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-3 py-1 text-xs text-[var(--text-primary)] transition hover:border-[var(--accent-teal)]/70 hover:bg-[var(--bg-elevated)]"
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}

            {chatBusy && (
              <div className="flex items-center gap-3">
                <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--accent-amber)]">
                  <RefreshCw className="h-4 w-4 animate-spin" />
                </div>
                <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-secondary)] px-4 py-2.5 text-xs text-[var(--text-secondary)]">
                  {t.assistant.thinkingStages[thinkingStage]}
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}
      </div>

      {/* Multi-line Auto-Growing Composer */}
      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2 shadow-sm"
      >
        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={t.assistant.inputPlaceholder}
            disabled={chatBusy}
            className="bidi-auto max-h-[140px] min-h-[38px] flex-1 resize-none bg-transparent px-3 py-2 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:outline-none disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={chatBusy || !draft.trim()}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-[var(--accent-amber)] px-4 py-2.5 text-xs font-semibold text-[#080D14] transition hover:brightness-105 disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            <span>{t.assistant.send}</span>
          </button>
        </div>
        <div className="px-3 pt-1 text-[10px] text-[var(--text-secondary)]">
          {t.assistant.composerHint}
        </div>
      </form>
    </div>
  )
}
