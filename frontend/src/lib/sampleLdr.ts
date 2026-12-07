import type { BomItem, ModelStats } from "@/types/brick";

/**
 * Mô hình kim tự tháp LEGO mẫu (3 tầng: 6x6 -> 4x4 -> 2x2 studs)
 * Tuân thủ chuẩn SHARED_CONTRACT.md:
 * - 1 stud = 20 LDU, 1 brick = 24 LDU (3 plates)
 * - Gốc tọa độ tại tâm (0, 0) theo X/Z, đáy đặt tại Y = 0, phát triển theo -Y
 * - Sử dụng gạch chuẩn 3001.dat (Brick 2 x 4) và 3003.dat (Brick 2 x 2)
 */
export const SAMPLE_PYRAMID_LDR = [
  "0 Brick Reverse AI - Sample Pyramid",
  "0 Name: sample_pyramid.ldr",
  "0 Author: Brick Reverse AI",
  "0 !LDRAW_ORG Unofficial_Model",
  "0 // Tang 1 (6x6 studs, Y = -24 LDU, day tai Y = 0)",
  "1 4 -20 -24 -40 1 0 0 0 1 0 0 0 1 3001.dat",
  "1 4 40 -24 -20 0 0 1 0 1 0 -1 0 0 3001.dat",
  "1 4 20 -24 40 1 0 0 0 1 0 0 0 1 3001.dat",
  "1 4 -40 -24 20 0 0 1 0 1 0 -1 0 0 3001.dat",
  "1 4 0 -24 0 1 0 0 0 1 0 0 0 1 3003.dat",
  "0 // Tang 2 (4x4 studs, Y = -48 LDU)",
  "1 14 0 -48 -20 1 0 0 0 1 0 0 0 1 3001.dat",
  "1 14 0 -48 20 1 0 0 0 1 0 0 0 1 3001.dat",
  "0 // Tang 3 (2x2 studs, Y = -72 LDU)",
  "1 1 0 -72 0 1 0 0 0 1 0 0 0 1 3003.dat",
  "0 STEP",
].join("\n");

export const SAMPLE_PYRAMID_BOM: BomItem[] = [
  {
    part_id: "3001",
    part_name: "Brick 2 x 4",
    color_id: 4,
    count: 4,
  },
  {
    part_id: "3001",
    part_name: "Brick 2 x 4",
    color_id: 14,
    count: 2,
  },
  {
    part_id: "3003",
    part_name: "Brick 2 x 2",
    color_id: 4,
    count: 1,
  },
  {
    part_id: "3003",
    part_name: "Brick 2 x 2",
    color_id: 1,
    count: 1,
  },
];

export const SAMPLE_PYRAMID_STATS: ModelStats = {
  total_bricks: 8,
  dimensions_studs: {
    x: 6,
    y_plates: 9,
    z: 6,
  },
};
