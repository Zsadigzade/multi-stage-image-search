import { useEffect, useCallback, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  X,
  Loader2,
  ToggleLeft,
  ToggleRight,
  AlertCircle,
  Images,
  ExternalLink,
} from "lucide-react";
import { megabytes } from "../lib/modelStatus";
import { retryUnlessRejected } from "../lib/retrieval";
import { getHeatmap, heatmapDownload } from "../services/api";
import HeatmapNote from "./HeatmapNote";
import { useState } from "react";
import clsx from "clsx";

function DetailRow({ label, children, mono = false }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5">
      <dt className="text-micro text-graphite-500 flex-shrink-0">{label}</dt>
      <dd
        className={clsx(
          "text-xs text-graphite-300 text-right break-all",
          mono && "measure",
        )}
      >
        {children}
      </dd>
    </div>
  );
}

export default function ImagePreviewModal({
  target,
  stats,
  onSimilarSearch,
  onClose,
}) {
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [naturalSize, setNaturalSize] = useState(null);
  const dialogRef = useRef(null);
  const closeButtonRef = useRef(null);
  const previousFocusRef = useRef(null);

  const [downloadAccepted, setDownloadAccepted] = useState(false);

  const canFetchHeatmap = Boolean(target.query || target.queryRef);

  // A map that needs a model the browser does not hold yet is drawn only when asked.
  // Not cached past the preview: once the model is in, the next one draws at once.
  const { data: download, isPending: checkingDownload } = useQuery({
    queryKey: ["heatmap-download", target.queryRef ?? null],
    queryFn: () => heatmapDownload(target.queryRef ?? null),
    enabled: canFetchHeatmap,
    gcTime: 0,
  });
  const awaitingConsent = Boolean(download) && !downloadAccepted;

  const {
    data: heatmapData,
    isLoading,
    isError,
    error: heatmapError,
  } = useQuery({
    queryKey: ["heatmap", target.imageId, target.query, target.queryRef],
    queryFn: () =>
      getHeatmap(target.imageId, target.query ?? "", target.queryRef),
    enabled: canFetchHeatmap && !checkingDownload && !awaitingConsent,
    staleTime: 1000 * 60 * 10,
    retry: retryUnlessRejected,
  });

  const handleKeyDown = useCallback(
    (e) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (e.key !== "Tab") return;

      const focusable = [
        ...(dialogRef.current?.querySelectorAll(
          "button:not([disabled]), a[href]",
        ) ?? []),
      ];
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    },
    [onClose],
  );
  useEffect(() => {
    previousFocusRef.current = document.activeElement;
    closeButtonRef.current?.focus();
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      previousFocusRef.current?.focus?.();
    };
  }, [handleKeyDown]);

  useEffect(() => {
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = "";
    };
  }, []);

  const heatmapSrc = heatmapData?.heatmap_base64
    ? `data:image/jpeg;base64,${heatmapData.heatmap_base64}`
    : null;

  const displaySrc =
    showHeatmap && heatmapSrc
      ? heatmapSrc
      : target.fullUrl || target.thumbnailUrl;

  const hasScores =
    typeof target.retrievalScore === "number" &&
    typeof target.rerankScore === "number";
  const retrieval = hasScores ? target.retrievalScore.toFixed(4) : null;
  const rerank = hasScores ? target.rerankScore.toFixed(4) : null;
  const stage2Unchanged = hasScores && retrieval === rerank;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 animate-fade-in"
      onClick={onClose}
      role="presentation"
    >
      <div
        ref={dialogRef}
        className="card max-w-4xl w-full max-h-[90vh] flex flex-col animate-slide-up"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="preview-title"
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-ink-800">
          <div className="flex flex-col min-w-0">
            <span
              id="preview-title"
              className="text-sm font-medium text-paper truncate"
            >
              {target.filename}
            </span>
            {target.query && (
              <span className="text-xs text-graphite-500 truncate">
                Query: &quot;{target.query}&quot;
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 ml-4">
            {canFetchHeatmap && heatmapSrc && (
              <button
                onClick={() => setShowHeatmap((v) => !v)}
                className="flex items-center gap-1.5 btn-ghost text-xs"
              >
                {showHeatmap ? (
                  <ToggleRight size={16} className="text-paper" />
                ) : (
                  <ToggleLeft size={16} />
                )}
                {showHeatmap ? "Heatmap on" : "Heatmap off"}
              </button>
            )}

            <button
              ref={closeButtonRef}
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-ink-800 text-graphite-500 hover:text-white transition-colors"
              aria-label="Close"
            >
              <X size={16} />
            </button>
          </div>
        </div>

        <div className="flex-1 flex flex-col md:flex-row min-h-0 overflow-y-auto md:overflow-hidden">
          <div className="relative flex-1 overflow-hidden flex items-center justify-center bg-ink-950 min-h-0">
            {isLoading && canFetchHeatmap && (
              <div className="absolute inset-0 flex items-center justify-center bg-ink-950/70 z-10">
                <Loader2 size={32} className="text-paper animate-spin" />
              </div>
            )}

            {isError && (
              <div className="absolute bottom-4 inset-x-4 mx-auto w-fit max-w-md text-xs text-signal bg-ink-800 px-3 py-1.5 rounded-lg z-10">
                <p className="flex items-center justify-center gap-1.5">
                  <AlertCircle size={12} className="flex-shrink-0" />
                  Could not generate heatmap
                </p>
                {heatmapError?.response?.data?.detail && (
                  <p className="mt-1 text-center text-graphite-400">
                    {heatmapError.response.data.detail}
                  </p>
                )}
              </div>
            )}

            {!canFetchHeatmap && (
              <div className="absolute bottom-4 left-1/2 -translate-x-1/2 text-xs text-graphite-500 bg-ink-900 px-3 py-1.5 rounded-lg z-10">
                No query to explain this result against
              </div>
            )}

            {awaitingConsent && (
              <div className="absolute bottom-4 inset-x-4 mx-auto w-fit max-w-md flex flex-col items-center gap-2 text-center text-xs bg-ink-900 border border-ink-800 px-3 py-2.5 rounded-lg z-10">
                <p className="text-graphite-400">
                  The heatmap needs the {download.label}: a one-time
                  {download.bytes ? ` ${megabytes(download.bytes)} ` : " "}
                  download. The browser keeps it afterwards.
                </p>
                <button
                  onClick={() => setDownloadAccepted(true)}
                  className="btn btn-primary text-xs"
                >
                  Show heatmap
                </button>
              </div>
            )}

            <img
              src={displaySrc}
              alt={target.filename}
              onLoad={(e) =>
                setNaturalSize({
                  w: e.currentTarget.naturalWidth,
                  h: e.currentTarget.naturalHeight,
                })
              }
              className={clsx(
                "w-full h-full max-h-[70vh] object-contain p-4 sm:p-8 transition-opacity duration-300",
                isLoading && canFetchHeatmap ? "opacity-30" : "opacity-100",
              )}
            />
          </div>

          <aside
            className="md:w-72 flex-shrink-0 border-t md:border-t-0 md:border-l border-ink-800
                     px-4 py-3 md:overflow-y-auto"
            data-testid="preview-details"
          >
            <dl className="divide-y divide-ink-800/70">
              {typeof target.rank === "number" &&
                typeof target.total === "number" && (
                  <DetailRow label="rank">
                    <span className="text-paper font-medium">
                      #{target.rank} of {target.total}
                    </span>
                  </DetailRow>
                )}

              <DetailRow label="image id" mono>
                {target.imageId}
              </DetailRow>
              <DetailRow label="file" mono>
                {target.filename}
              </DetailRow>

              {naturalSize && (
                <DetailRow label="pixels">
                  {naturalSize.w} × {naturalSize.h}
                </DetailRow>
              )}

              {target.query && (
                <DetailRow label="query">&quot;{target.query}&quot;</DetailRow>
              )}

              {hasScores && (
                <>
                  <DetailRow label="stage 1 retrieval" mono>
                    {retrieval}
                  </DetailRow>
                  <DetailRow label="stage 2 re-score" mono>
                    {rerank}
                  </DetailRow>
                </>
              )}
            </dl>

            {stage2Unchanged && (
              <p
                className="mt-3 text-[11px] leading-relaxed text-graphite-500 bg-ink-900/60
                         border border-ink-800 rounded-lg px-2.5 py-2"
                data-testid="stage2-unchanged"
              >
                Stage 2 left this score unchanged. It re-scores stage 1&apos;s
                candidates with exact cosine in the same embedding space, so it
                only reorders near-ties the index got wrong.
              </p>
            )}

            <div className="mt-4 flex flex-col gap-2">
              {onSimilarSearch && (
                <button
                  onClick={() => onSimilarSearch(target.imageId)}
                  className="btn btn-primary w-full flex items-center justify-center gap-1.5 text-xs"
                >
                  <Images size={13} />
                  Find similar
                </button>
              )}
              <a
                href={target.fullUrl || target.thumbnailUrl}
                target="_blank"
                rel="noreferrer"
                className="btn w-full flex items-center justify-center gap-1.5 text-xs"
              >
                <ExternalLink size={13} />
                Open original
              </a>
            </div>
          </aside>
        </div>

        {showHeatmap && heatmapSrc && (
          <div
            className="px-4 py-2.5 border-t border-ink-800 text-xs text-graphite-500 space-y-1"
            data-testid="heatmap-method"
          >
            <HeatmapNote heatmap={heatmapData} stats={stats} />
          </div>
        )}
      </div>
    </div>
  );
}
