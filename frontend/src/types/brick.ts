export type ImageViewAngle =
  | "front"
  | "left"
  | "back"
  | "right"
  | "top"
  | "other";

export interface SelectedAngleImage {
  id: string;
  file: File;
  previewUrl: string;
  view: ImageViewAngle;
}

export interface BomItem {
  part_id: string;
  part_name: string;
  color_id: number;
  count: number;
}

export interface ModelStats {
  total_bricks: number;
  dimensions_studs: {
    x: number;
    y_plates: number;
    z: number;
  };
}

export interface ConvertResponse {
  ldr_content: string;
  bom: BomItem[];
  stats: ModelStats;
  run_id?: string;
  mock_mode?: boolean;
}

export interface ApiErrorResponse {
  detail?: string;
}
