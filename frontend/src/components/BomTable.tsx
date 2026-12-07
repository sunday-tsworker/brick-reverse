"use client";

import React from "react";
import { getLDrawColorInfo } from "@/lib/ldrawColors";
import type { BomItem, ModelStats } from "@/types/brick";

interface BomTableProps {
  bom: BomItem[];
  stats: ModelStats;
}

export default function BomTable({ bom, stats }: BomTableProps) {
  return (
    <aside className="flex h-full flex-col rounded-2xl border border-slate-200 bg-white shadow-sm">
      {/* Header */}
      <div className="border-b border-slate-100 px-4 py-3.5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Danh sách mảnh ghép (BOM)
          </h2>
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
            {bom.length} loại
          </span>
        </div>

        {/* Summary Stats */}
        <div className="mt-3 grid grid-cols-2 gap-2">
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 px-3 py-2">
            <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
              Tổng số gạch
            </p>
            <p className="mt-0.5 text-lg font-bold tabular-nums text-slate-900">
              {stats.total_bricks}
            </p>
          </div>
          <div className="rounded-xl border border-slate-100 bg-slate-50/80 px-3 py-2">
            <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
              Kích thước (Studs)
            </p>
            <p className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">
              {stats.dimensions_studs.x} × {stats.dimensions_studs.z}
              <span className="ml-1 text-xs font-normal text-slate-500">
                ({stats.dimensions_studs.y_plates} plates)
              </span>
            </p>
          </div>
        </div>
      </div>

      {/* Table */}
      <div className="min-h-0 flex-1 overflow-auto">
        {bom.length === 0 ? (
          <div className="flex h-40 items-center justify-center px-4 text-center text-sm text-slate-400">
            Chưa có dữ liệu mảnh ghép.
          </div>
        ) : (
          <table className="w-full border-collapse text-left text-xs">
            <thead className="sticky top-0 z-10 border-b border-slate-200 bg-slate-50/95 text-[11px] font-semibold uppercase tracking-wide text-slate-500 backdrop-blur-sm">
              <tr>
                <th className="px-3 py-2.5">Màu</th>
                <th className="px-2 py-2.5">Mã</th>
                <th className="px-2 py-2.5">Tên gạch</th>
                <th className="px-3 py-2.5 text-right">SL</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {bom.map((item) => {
                const colorInfo = getLDrawColorInfo(item.color_id);
                const normalizedPartId = item.part_id.replace(/\.dat$/i, "");
                return (
                  <tr
                    key={`${normalizedPartId}-${item.color_id}`}
                    className="transition-colors hover:bg-slate-50/80"
                  >
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-2">
                        <span
                          className="inline-block h-4 w-4 shrink-0 rounded-md border border-slate-300/80 shadow-xs"
                          style={{ backgroundColor: colorInfo.hex }}
                          title={`${colorInfo.name} (ID: ${item.color_id})`}
                        />
                        <span
                          className="max-w-[72px] truncate text-[11px] text-slate-600"
                          title={`${colorInfo.name} (#${item.color_id})`}
                        >
                          {colorInfo.name}
                        </span>
                      </div>
                    </td>
                    <td className="px-2 py-2.5 font-mono font-medium text-slate-800">
                      {normalizedPartId}
                    </td>
                    <td className="px-2 py-2.5 text-slate-700">
                      {item.part_name}
                    </td>
                    <td className="px-3 py-2.5 text-right font-semibold tabular-nums text-slate-900">
                      ×{item.count}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </aside>
  );
}
