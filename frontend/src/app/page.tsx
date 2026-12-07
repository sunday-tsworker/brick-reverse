"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import BomTable from "@/components/BomTable";
import {
  SAMPLE_PYRAMID_BOM,
  SAMPLE_PYRAMID_LDR,
  SAMPLE_PYRAMID_STATS,
} from "@/lib/sampleLdr";
import type {
  ApiErrorResponse,
  BomItem,
  ConvertResponse,
  ImageViewAngle,
  ModelStats,
  SelectedAngleImage,
} from "@/types/brick";

const LdrViewer = dynamic(() => import("@/components/LdrViewer"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center rounded-2xl border border-slate-200 bg-[#f3f5f8] text-sm text-slate-500">
      Đang khởi tạo trình xem 3D...
    </div>
  ),
});

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const MAX_IMAGES = 6;

const VIEW_ANGLE_ORDER: ImageViewAngle[] = [
  "front",
  "left",
  "back",
  "right",
  "top",
  "other",
];

const VIEW_ANGLE_LABELS: Record<ImageViewAngle, string> = {
  front: "Mặt trước (Front)",
  left: "Bên trái (Left)",
  back: "Mặt sau (Back)",
  right: "Bên phải (Right)",
  top: "Từ trên (Top)",
  other: "Góc khác (Other)",
};

const ACCEPTED_IMAGE_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
]);

function isSupportedImageFile(file: File): boolean {
  if (ACCEPTED_IMAGE_TYPES.has(file.type)) return true;
  return /\.(jpe?g|png|webp)$/i.test(file.name);
}

export default function HomePage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Input controls state
  const [selectedImages, setSelectedImages] = useState<SelectedAngleImage[]>(
    []
  );
  const activePreviewUrlsRef = useRef<Set<string>>(new Set());
  const nextImageIdRef = useRef<number>(0);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [resolution, setResolution] = useState<number>(24);

  // Conversion & Viewer state (initialized with sample pyramid .ldr)
  const [ldrContent, setLdrContent] = useState<string>(SAMPLE_PYRAMID_LDR);
  const [bom, setBom] = useState<BomItem[]>(SAMPLE_PYRAMID_BOM);
  const [stats, setStats] = useState<ModelStats>(SAMPLE_PYRAMID_STATS);
  const [modelTitle, setModelTitle] = useState<string>(
    "Mẫu thử nghiệm: Kim tự tháp (3001.dat, 3003.dat)"
  );
  const [isSampleModel, setIsSampleModel] = useState<boolean>(true);
  const [isMockResult, setIsMockResult] = useState<boolean>(false);
  const [lastRunId, setLastRunId] = useState<string | null>(null);
  const [isConverting, setIsConverting] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);

  // Cleanup all active object URLs on unmount
  useEffect(() => {
    const activeUrls = activePreviewUrlsRef.current;
    return () => {
      activeUrls.forEach((url) => URL.revokeObjectURL(url));
      activeUrls.clear();
    };
  }, []);

  const handleClearAllImages = useCallback(() => {
    selectedImages.forEach((item) => {
      URL.revokeObjectURL(item.previewUrl);
      activePreviewUrlsRef.current.delete(item.previewUrl);
    });
    setSelectedImages([]);
    setUploadNotice(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }, [selectedImages]);

  const handleRemoveImage = useCallback(
    (id: string) => {
      const target = selectedImages.find((item) => item.id === id);
      if (target) {
        URL.revokeObjectURL(target.previewUrl);
        activePreviewUrlsRef.current.delete(target.previewUrl);
      }
      setSelectedImages((prev) => prev.filter((item) => item.id !== id));
      setUploadNotice(null);
    },
    [selectedImages]
  );

  const handleChangeImageView = useCallback(
    (id: string, view: ImageViewAngle) => {
      setSelectedImages((prev) =>
        prev.map((item) => (item.id === id ? { ...item, view } : item))
      );
    },
    []
  );

  const handleAddFiles = useCallback(
    (fileList: FileList | File[] | null | undefined) => {
      const incoming = Array.from(fileList ?? []);
      if (incoming.length === 0) return;

      const validFiles = incoming.filter(isSupportedImageFile);
      const invalidCount = incoming.length - validFiles.length;

      if (validFiles.length === 0) {
        setUploadNotice(
          "Định dạng ảnh không hợp lệ. Vui lòng chọn .jpg, .png hoặc .webp."
        );
        return;
      }

      const remainingSlots = MAX_IMAGES - selectedImages.length;
      if (remainingSlots <= 0) {
        setUploadNotice(
          `Đã đạt tối đa ${MAX_IMAGES} ảnh góc chụp. Vui lòng xóa bớt ảnh trước khi thêm mới.`
        );
        return;
      }

      const filesToAdd = validFiles.slice(0, remainingSlots);
      const truncatedCount = validFiles.length - filesToAdd.length;

      const usedViews = new Set(selectedImages.map((item) => item.view));
      const availableViews = VIEW_ANGLE_ORDER.filter(
        (angle) => !usedViews.has(angle)
      );

      const newItems: SelectedAngleImage[] = filesToAdd.map((file, index) => {
        const previewUrl = URL.createObjectURL(file);
        activePreviewUrlsRef.current.add(previewUrl);
        nextImageIdRef.current += 1;
        return {
          id: `angle-img-${nextImageIdRef.current}`,
          file,
          previewUrl,
          view: availableViews[index] ?? "other",
        };
      });

      setSelectedImages((prev) => [...prev, ...newItems].slice(0, MAX_IMAGES));
      setApiError(null);

      if (truncatedCount > 0 && invalidCount > 0) {
        setUploadNotice(
          `Tối đa ${MAX_IMAGES} ảnh: đã thêm ${filesToAdd.length} ảnh hợp lệ, bỏ qua ${truncatedCount} ảnh vượt giới hạn và ${invalidCount} tệp sai định dạng.`
        );
      } else if (truncatedCount > 0) {
        setUploadNotice(
          `Chỉ hỗ trợ tối đa ${MAX_IMAGES} ảnh góc chụp. Đã giữ lại ${MAX_IMAGES} ảnh đầu tiên (bỏ qua ${truncatedCount} ảnh vượt quá).`
        );
      } else if (invalidCount > 0) {
        setUploadNotice(
          `Đã bỏ qua ${invalidCount} tệp không đúng định dạng (.jpg, .png, .webp).`
        );
      } else {
        setUploadNotice(null);
      }
    },
    [selectedImages]
  );

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      e.stopPropagation();
      setIsDragging(false);
      handleAddFiles(e.dataTransfer.files);
    },
    [handleAddFiles]
  );

  const handleConvert = useCallback(async () => {
    if (selectedImages.length === 0) {
      setApiError("Vui lòng chọn hoặc kéo thả ít nhất một ảnh đầu vào trước.");
      return;
    }

    setIsConverting(true);
    setApiError(null);

    try {
      const formData = new FormData();
      selectedImages.forEach((item) => formData.append("images", item.file));
      formData.append(
        "views",
        JSON.stringify(selectedImages.map((item) => item.view))
      );
      formData.append("resolution", String(resolution));

      const response = await fetch(`${API_BASE_URL}/api/convert`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        let detail = `Lỗi máy chủ (${response.status})`;
        try {
          const errJson = (await response.json()) as ApiErrorResponse;
          if (errJson.detail) {
            detail = errJson.detail;
          }
        } catch {
          // Ignore non-JSON error body
        }
        throw new Error(detail);
      }

      const isMockHeader = response.headers.get("X-Mock-Mode") === "true";
      const runIdHeader = response.headers.get("X-Run-Id");
      const data = (await response.json()) as ConvertResponse;
      const first = selectedImages[0];
      setLdrContent(data.ldr_content);
      setBom(data.bom);
      setStats(data.stats);
      setModelTitle(
        selectedImages.length === 1
          ? `${first.file.name} (${resolution} studs)`
          : `${first.file.name} (+${selectedImages.length - 1} góc · ${resolution} studs)`
      );
      setIsSampleModel(false);
      setIsMockResult(isMockHeader || data.mock_mode === true);
      setLastRunId(runIdHeader ?? data.run_id ?? null);
    } catch (err) {
      if (err instanceof TypeError && err.message.includes("fetch")) {
        setApiError(
          `Không thể kết nối tới backend (${API_BASE_URL}/api/convert). Hãy đảm bảo server FastAPI đang chạy.`
        );
      } else {
        setApiError(
          err instanceof Error
            ? err.message
            : "Đã xảy ra lỗi khi chuyển đổi ảnh sang mô hình LEGO."
        );
      }
    } finally {
      setIsConverting(false);
    }
  }, [selectedImages, resolution]);

  const handleDownloadLdr = useCallback(() => {
    if (!ldrContent.trim()) return;
    const blob = new Blob([ldrContent], {
      type: "text/plain;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const baseName =
      !isSampleModel && selectedImages.length > 0
        ? selectedImages[0].file.name.replace(/\.[^/.]+$/, "")
        : "sample_pyramid";
    link.href = url;
    link.download = `${baseName}_${resolution}studs.ldr`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [ldrContent, isSampleModel, selectedImages, resolution]);

  const handleResetSample = useCallback(() => {
    setLdrContent(SAMPLE_PYRAMID_LDR);
    setBom(SAMPLE_PYRAMID_BOM);
    setStats(SAMPLE_PYRAMID_STATS);
    setModelTitle("Mẫu thử nghiệm: Kim tự tháp (3001.dat, 3003.dat)");
    setIsSampleModel(true);
    setIsMockResult(false);
    setLastRunId(null);
    setApiError(null);
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-red-600 text-white shadow-sm">
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                className="h-5 w-5"
                aria-hidden="true"
              >
                <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" />
                <polyline points="3.27 6.96 12 12.01 20.73 6.96" />
                <line x1="12" y1="22.08" x2="12" y2="12" />
              </svg>
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">
                Brick Reverse AI
              </h1>
              <p className="text-xs text-slate-500">{modelTitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {!isSampleModel && (
              <button
                type="button"
                onClick={handleResetSample}
                className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
              >
                Xem lại mẫu mặc định
              </button>
            )}
            <button
              type="button"
              onClick={handleDownloadLdr}
              disabled={!ldrContent.trim()}
              className="inline-flex items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                className="h-4 w-4"
                aria-hidden="true"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="7 10 12 15 17 10" />
                <line x1="12" y1="15" x2="12" y2="3" />
              </svg>
              Tải file .ldr
            </button>
          </div>
        </div>
      </header>

      {/* Main 3-Column Studio Workspace */}
      <main className="mx-auto grid w-full max-w-[1680px] flex-1 grid-cols-1 gap-4 p-4 sm:p-6 lg:grid-cols-[310px_minmax(0,1fr)_340px]">
        {/* Left Column: Image Upload + Resolution Slider */}
        <section className="flex flex-col gap-4">
          {/* Drag & Drop Multi-Angle Image Input */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Ảnh đầu vào
                  </h2>
                  <span className="rounded-md bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-600">
                    {selectedImages.length}/{MAX_IMAGES}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-500">
                  Hỗ trợ 1–6 ảnh (.jpg, .png, .webp)
                </p>
              </div>
              {selectedImages.length > 0 && (
                <button
                  type="button"
                  onClick={handleClearAllImages}
                  className="shrink-0 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-600 transition hover:bg-slate-100 hover:text-slate-900"
                >
                  Xóa tất cả
                </button>
              )}
            </div>

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
              className="hidden"
              onChange={(e) => {
                handleAddFiles(e.target.files);
                e.target.value = "";
              }}
            />

            {selectedImages.length < MAX_IMAGES && (
              <div
                role="button"
                tabIndex={0}
                onClick={() => fileInputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
                className={`mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed text-center transition ${
                  selectedImages.length === 0 ? "min-h-[175px] p-4" : "px-3 py-3"
                } ${
                  isDragging
                    ? "border-blue-500 bg-blue-50/70"
                    : "border-slate-300 bg-slate-50/60 hover:border-slate-400 hover:bg-slate-50"
                }`}
              >
                {selectedImages.length === 0 ? (
                  <div className="flex flex-col items-center gap-2">
                    <div className="flex h-11 w-11 items-center justify-center rounded-full bg-white text-slate-500 shadow-xs ring-1 ring-slate-200">
                      <svg
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        className="h-5 w-5"
                        aria-hidden="true"
                      >
                        <rect
                          x="3"
                          y="3"
                          width="18"
                          height="18"
                          rx="2"
                          ry="2"
                        />
                        <circle cx="8.5" cy="8.5" r="1.5" />
                        <polyline points="21 15 16 10 5 21" />
                      </svg>
                    </div>
                    <p className="text-xs font-medium text-slate-700">
                      Kéo thả nhiều ảnh vào đây hoặc{" "}
                      <span className="text-blue-600 underline underline-offset-2">
                        chọn từ máy
                      </span>
                    </p>
                    <p className="text-[11px] text-slate-400">
                      Tối đa {MAX_IMAGES} góc chụp để dựng khối LEGO 3D chuẩn hơn
                    </p>
                  </div>
                ) : (
                  <p className="text-xs font-medium text-slate-600">
                    Kéo thả thêm ảnh vào đây hoặc{" "}
                    <span className="text-blue-600 underline underline-offset-2">
                      chọn thêm
                    </span>{" "}
                    (còn {MAX_IMAGES - selectedImages.length} vị trí)
                  </p>
                )}
              </div>
            )}

            {selectedImages.length > 0 && (
              <div className="mt-3 flex max-h-[340px] flex-col gap-2 overflow-y-auto pr-0.5">
                {selectedImages.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-slate-50/70 p-2"
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={item.previewUrl}
                      alt={`Xem trước ${item.file.name}`}
                      className="h-14 w-14 shrink-0 rounded-lg border border-slate-200 bg-white object-cover"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-start justify-between gap-1">
                        <div className="min-w-0">
                          <p
                            className="truncate text-xs font-medium text-slate-800"
                            title={item.file.name}
                          >
                            {item.file.name}
                          </p>
                          <p className="text-[11px] text-slate-400">
                            {(item.file.size / 1024).toFixed(1)} KB
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRemoveImage(item.id)}
                          aria-label={`Xóa ảnh ${item.file.name}`}
                          title="Xóa ảnh"
                          className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-sm font-semibold text-slate-400 transition hover:bg-slate-200/70 hover:text-slate-700"
                        >
                          ×
                        </button>
                      </div>
                      <select
                        value={item.view}
                        onChange={(e) =>
                          handleChangeImageView(
                            item.id,
                            e.target.value as ImageViewAngle
                          )
                        }
                        aria-label={`Góc chụp cho ${item.file.name}`}
                        className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-700 focus:border-blue-500 focus:outline-none"
                      >
                        {VIEW_ANGLE_ORDER.map((angle) => (
                          <option key={angle} value={angle}>
                            {VIEW_ANGLE_LABELS[angle]}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {selectedImages.length > 0 && selectedImages.length < MAX_IMAGES && (
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-3 flex w-full items-center justify-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
              >
                + Thêm góc ảnh
              </button>
            )}

            {uploadNotice && (
              <div
                role="alert"
                className="mt-3 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800"
              >
                {uploadNotice}
              </div>
            )}
          </div>

          {/* Resolution Slider (16 - 48 studs) */}
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between">
              <label
                htmlFor="resolution-slider"
                className="text-sm font-semibold text-slate-900"
              >
                Độ phân giải mô hình
              </label>
              <span className="rounded-lg bg-blue-50 px-2.5 py-1 font-mono text-xs font-semibold text-blue-700">
                {resolution} studs
              </span>
            </div>
            <p className="mt-1 text-xs text-slate-500">
              Số stud tối đa theo chiều lớn nhất (X hoặc Z).
            </p>

            <input
              id="resolution-slider"
              type="range"
              min={16}
              max={48}
              step={1}
              value={resolution}
              onChange={(e) => setResolution(Number(e.target.value))}
              className="mt-3.5 h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-blue-600"
            />

            <div className="mt-2 flex justify-between text-[11px] font-medium text-slate-400">
              {[16, 24, 32, 40, 48].map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => setResolution(preset)}
                  className={`rounded px-1.5 py-0.5 transition ${
                    resolution === preset
                      ? "bg-slate-200 text-slate-800"
                      : "hover:text-slate-700"
                  }`}
                >
                  {preset}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleConvert}
              disabled={selectedImages.length === 0 || isConverting}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300 disabled:text-slate-500"
            >
              {isConverting ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />
                  Đang dựng mô hình...
                </>
              ) : (
                "Chuyển đổi sang LEGO 3D"
              )}
            </button>

            {apiError && (
              <div
                role="alert"
                className="mt-3 rounded-xl border border-red-200 bg-red-50 px-3 py-2.5 text-xs leading-relaxed text-red-700"
              >
                {apiError}
              </div>
            )}
          </div>
        </section>

        {/* Center Column: 3D LDraw Canvas */}
        <section className="flex min-h-[480px] flex-col gap-3 lg:h-[calc(100vh-7.5rem)]">
          {!isSampleModel && isMockResult && (
            <div
              role="status"
              className="flex flex-wrap items-start justify-between gap-2 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs leading-relaxed text-amber-900 shadow-xs"
            >
              <div className="flex items-start gap-2">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
                  aria-hidden="true"
                >
                  <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
                  <line x1="12" y1="9" x2="12" y2="13" />
                  <line x1="12" y1="17" x2="12.01" y2="17" />
                </svg>
                <span>
                  Đang chạy ở chế độ Mock (
                  <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-[11px]">
                    MOCK_MODE=true
                  </code>
                  ): mô hình được dựng giả lập cục bộ. Hãy tắt{" "}
                  <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-[11px]">
                    MOCK_MODE
                  </code>{" "}
                  và cấu hình{" "}
                  <code className="rounded bg-amber-100 px-1 py-0.5 font-mono text-[11px]">
                    AI_3D_API_KEY
                  </code>{" "}
                  ở backend để dựng từ ảnh thật.
                </span>
              </div>
              {lastRunId && (
                <span className="shrink-0 rounded-md bg-amber-100/80 px-2 py-0.5 font-mono text-[11px] text-amber-800">
                  Run: {lastRunId}
                </span>
              )}
            </div>
          )}

          {stats.total_bricks > 2500 && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs text-slate-600 shadow-xs">
              <div className="flex items-center gap-2">
                <span className="h-2 w-2 shrink-0 rounded-full bg-blue-500" />
                <span>
                  Mô hình có số lượng gạch lớn (
                  {stats.total_bricks.toLocaleString("vi-VN")} viên) — thao tác
                  xoay và thu phóng 3D có thể cần thêm thời gian xử lý.
                </span>
              </div>
              {!isMockResult && lastRunId && (
                <span className="shrink-0 font-mono text-[11px] text-slate-400">
                  Run: {lastRunId}
                </span>
              )}
            </div>
          )}

          <div className="min-h-0 flex-1">
            <LdrViewer ldrContent={ldrContent} />
          </div>
        </section>

        {/* Right Column: Bill of Materials (BOM) */}
        <section className="min-h-[380px] lg:h-[calc(100vh-7.5rem)]">
          <BomTable bom={bom} stats={stats} />
        </section>
      </main>
    </div>
  );
}
