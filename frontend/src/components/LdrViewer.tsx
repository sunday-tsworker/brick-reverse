"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { LDrawLoader } from "three/examples/jsm/loaders/LDrawLoader.js";
import { LDrawConditionalLineMaterial } from "three/examples/jsm/materials/LDrawConditionalLineMaterial.js";

export interface LdrViewerProps {
  ldrContent: string;
  partsLibraryPath?: string;
  className?: string;
  onLoadError?: (message: string | null) => void;
}

type LoadStatus = "loading" | "ready" | "error";

const STUD_LDU = 20;
const DEFAULT_GRID_STUDS = 32;
const DEFAULT_SHADOW_BOUND = 320;
const KEY_LIGHT_BASE_OFFSET = new THREE.Vector3(240, 360, 220);

function disposeMaterial(material: THREE.Material | THREE.Material[]): void {
  const materials = Array.isArray(material) ? material : [material];
  for (const mat of materials) {
    mat.dispose();
  }
}

function disposeGridHelper(grid: THREE.GridHelper): void {
  grid.geometry.dispose();
  disposeMaterial(grid.material);
}

function disposeObject3D(object: THREE.Object3D): void {
  object.traverse((child) => {
    const renderable = child as THREE.Mesh | THREE.LineSegments;
    if (renderable.geometry) {
      renderable.geometry.dispose();
    }
    if (renderable.material) {
      disposeMaterial(renderable.material);
    }
  });
}

function updateStudioBoundsForModel(
  box: THREE.Box3,
  scene: THREE.Scene,
  keyLight: THREE.DirectionalLight | null,
  gridRef: React.MutableRefObject<THREE.GridHelper | null>,
  shadowPlane: THREE.Mesh | null,
  showGrid: boolean
): void {
  const size = box.getSize(new THREE.Vector3());

  // Keep exact 1 cell = 20 LDU (1 stud) spacing and even division count so center axes align
  const studCount = Math.max(
    DEFAULT_GRID_STUDS,
    Math.ceil((Math.max(size.x, size.z) + 160) / STUD_LDU / 2) * 2
  );
  const gridSize = studCount * STUD_LDU;

  const currentGrid = gridRef.current;
  if (!currentGrid || currentGrid.userData.studCount !== studCount) {
    if (currentGrid) {
      scene.remove(currentGrid);
      disposeGridHelper(currentGrid);
    }
    const nextGrid = new THREE.GridHelper(gridSize, studCount, 0x94a3b8, 0xd4dde7);
    nextGrid.position.y = 0;
    nextGrid.visible = showGrid;
    nextGrid.userData.studCount = studCount;
    scene.add(nextGrid);
    gridRef.current = nextGrid;
  }

  if (shadowPlane) {
    const planeSize = Math.max(1200, gridSize * 1.5);
    shadowPlane.scale.set(planeSize, planeSize, 1);
  }

  if (keyLight) {
    // Expand shadow frustum and light distance to cover wide (48+ studs) and tall (60+ plates) models
    const maxAbsX = Math.max(Math.abs(box.min.x), Math.abs(box.max.x));
    const maxAbsY = Math.max(Math.abs(box.min.y), Math.abs(box.max.y));
    const maxAbsZ = Math.max(Math.abs(box.min.z), Math.abs(box.max.z));
    const maxCornerDist = Math.hypot(maxAbsX, maxAbsY, maxAbsZ);
    const shadowBound = Math.max(
      DEFAULT_SHADOW_BOUND,
      Math.ceil(maxCornerDist + 60)
    );

    const baseDist = KEY_LIGHT_BASE_OFFSET.length();
    const targetDist = Math.max(baseDist, shadowBound * 1.6);
    keyLight.position
      .copy(KEY_LIGHT_BASE_OFFSET)
      .multiplyScalar(targetDist / baseDist);

    keyLight.shadow.camera.left = -shadowBound;
    keyLight.shadow.camera.right = shadowBound;
    keyLight.shadow.camera.top = shadowBound;
    keyLight.shadow.camera.bottom = -shadowBound;
    keyLight.shadow.camera.near = 20;
    keyLight.shadow.camera.far = Math.max(1200, targetDist + shadowBound * 1.5);
    keyLight.shadow.camera.updateProjectionMatrix();
  }
}

function fitCameraToObject(
  object: THREE.Object3D,
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls
): void {
  object.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(object);
  if (box.isEmpty()) return;

  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 60);

  const fov = THREE.MathUtils.degToRad(camera.fov);
  const distance = (maxDim / 2 / Math.tan(fov / 2)) * 1.75;

  camera.position.set(
    center.x + distance * 0.68,
    center.y + distance * 0.54,
    center.z + distance * 0.72
  );
  camera.near = Math.max(0.5, distance * 0.01);
  camera.far = Math.max(4000, distance * 20);
  camera.updateProjectionMatrix();

  controls.target.copy(center);
  controls.minDistance = Math.max(20, maxDim * 0.45);
  controls.maxDistance = Math.max(1200, maxDim * 8);
  controls.update();
}

export default function LdrViewer({
  ldrContent,
  partsLibraryPath = "/ldraw/",
  className = "",
  onLoadError,
}: LdrViewerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const modelGroupRef = useRef<THREE.Group | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const keyLightRef = useRef<THREE.DirectionalLight | null>(null);
  const shadowPlaneRef = useRef<THREE.Mesh | null>(null);
  const showGridRef = useRef<boolean>(true);

  const [loadResult, setLoadResult] = useState<{
    content: string;
    status: "ready" | "error";
    error: string | null;
  }>({
    content: "",
    status: "ready",
    error: null,
  });
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(false);

  const trimmedLdr = ldrContent.trim();
  const status: LoadStatus = !trimmedLdr
    ? "ready"
    : loadResult.content !== trimmedLdr
    ? "loading"
    : loadResult.status;
  const errorMessage =
    status === "error" ? loadResult.error : null;

  const handleResetView = useCallback(() => {
    if (modelGroupRef.current && cameraRef.current && controlsRef.current) {
      fitCameraToObject(
        modelGroupRef.current,
        cameraRef.current,
        controlsRef.current
      );
    }
  }, []);

  // Initialize Three.js Studio Scene, Lighting, Grid & OrbitControls
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf3f5f8);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(40, width / height, 1, 5000);
    camera.position.set(180, 150, 200);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.style.display = "block";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    container.appendChild(renderer.domElement);

    // Subtle Studio IBL reflections for glossy ABS LEGO plastic
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmremGenerator.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    scene.environmentIntensity = 0.45;

    // Soft Studio Three-Point Lighting
    const hemiLight = new THREE.HemisphereLight(0xffffff, 0xdbe3ee, 0.85);
    hemiLight.position.set(0, 400, 0);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfffaf2, 1.35);
    keyLight.position.copy(KEY_LIGHT_BASE_OFFSET);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 20;
    keyLight.shadow.camera.far = 1200;
    keyLight.shadow.camera.left = -DEFAULT_SHADOW_BOUND;
    keyLight.shadow.camera.right = DEFAULT_SHADOW_BOUND;
    keyLight.shadow.camera.top = DEFAULT_SHADOW_BOUND;
    keyLight.shadow.camera.bottom = -DEFAULT_SHADOW_BOUND;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);
    keyLightRef.current = keyLight;

    const fillLight = new THREE.DirectionalLight(0xe4f0ff, 0.55);
    fillLight.position.set(-240, 200, -160);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffffff, 0.4);
    rimLight.position.set(0, 180, -280);
    scene.add(rimLight);

    // Coordinate Grid (1 cell = 20 LDU = 1 LEGO stud, initial 32x32 studs)
    const gridHelper = new THREE.GridHelper(
      DEFAULT_GRID_STUDS * STUD_LDU,
      DEFAULT_GRID_STUDS,
      0x94a3b8,
      0xd4dde7
    );
    gridHelper.position.y = 0;
    gridHelper.userData.studCount = DEFAULT_GRID_STUDS;
    scene.add(gridHelper);
    gridRef.current = gridHelper;

    // Ground plane receiving soft shadows (unit plane scaled dynamically with grid)
    const shadowPlaneGeo = new THREE.PlaneGeometry(1, 1);
    const shadowPlaneMat = new THREE.ShadowMaterial({ opacity: 0.12 });
    const shadowPlane = new THREE.Mesh(shadowPlaneGeo, shadowPlaneMat);
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -0.05;
    shadowPlane.scale.set(1200, 1200, 1);
    shadowPlane.receiveShadow = true;
    scene.add(shadowPlane);
    shadowPlaneRef.current = shadowPlane;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI * 0.88;
    controls.autoRotateSpeed = 1.6;
    controlsRef.current = controls;

    let animationFrameId = 0;
    const animate = () => {
      animationFrameId = window.requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const newWidth = Math.max(entry.contentRect.width, 1);
      const newHeight = Math.max(entry.contentRect.height, 1);
      camera.aspect = newWidth / newHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(newWidth, newHeight);
    });
    resizeObserver.observe(container);

    return () => {
      window.cancelAnimationFrame(animationFrameId);
      resizeObserver.disconnect();
      controls.dispose();

      if (modelGroupRef.current) {
        scene.remove(modelGroupRef.current);
        disposeObject3D(modelGroupRef.current);
        modelGroupRef.current = null;
      }

      if (gridRef.current) {
        scene.remove(gridRef.current);
        disposeGridHelper(gridRef.current);
        gridRef.current = null;
      }
      shadowPlaneGeo.dispose();
      shadowPlaneMat.dispose();
      envTarget.dispose();
      roomEnv.dispose();
      pmremGenerator.dispose();
      renderer.dispose();

      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }

      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      keyLightRef.current = null;
      shadowPlaneRef.current = null;
    };
  }, []);

  // Sync grid visibility & auto-rotate toggles without recreating scene
  useEffect(() => {
    showGridRef.current = showGrid;
    if (gridRef.current) {
      gridRef.current.visible = showGrid;
    }
  }, [showGrid]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate;
    }
  }, [autoRotate]);

  // Parse and render .ldr text whenever ldrContent changes
  useEffect(() => {
    const scene = sceneRef.current;
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!scene || !camera || !controls) return;

    if (!trimmedLdr) {
      if (modelGroupRef.current) {
        scene.remove(modelGroupRef.current);
        disposeObject3D(modelGroupRef.current);
        modelGroupRef.current = null;
      }
      onLoadError?.(null);
      return;
    }

    let cancelled = false;

    const loadModel = async () => {
      try {
        const loader = new LDrawLoader();
        loader.setConditionalLineMaterial(LDrawConditionalLineMaterial);
        loader.setPartsLibraryPath(partsLibraryPath);
        loader.smoothNormals = true;

        try {
          await loader.preloadMaterials(`${partsLibraryPath}LDConfig.ldr`);
        } catch {
          // Fallback to default materials if LDConfig.ldr is missing
        }
        loader.addDefaultMaterials();

        if (cancelled) return;

        loader.parse(
          trimmedLdr,
          (parsedGroup) => {
            if (cancelled) {
              disposeObject3D(parsedGroup);
              return;
            }

            // Bắt buộc xoay group mô hình góc Math.PI quanh trục X để khớp -Y up của LDraw với +Y up của Three.js
            parsedGroup.rotation.x = Math.PI;
            parsedGroup.updateMatrixWorld(true);

            // Căn đáy mô hình vừa khít trên mặt phẳng lưới Y = 0
            const initialBox = new THREE.Box3().setFromObject(parsedGroup);
            if (!initialBox.isEmpty()) {
              parsedGroup.position.y -= initialBox.min.y;
              parsedGroup.updateMatrixWorld(true);
            }

            const box = new THREE.Box3().setFromObject(parsedGroup);
            if (!box.isEmpty()) {
              updateStudioBoundsForModel(
                box,
                scene,
                keyLightRef.current,
                gridRef,
                shadowPlaneRef.current,
                showGridRef.current
              );
            }

            parsedGroup.traverse((child) => {
              if ((child as THREE.Mesh).isMesh) {
                child.castShadow = true;
                child.receiveShadow = true;
              }
            });

            if (modelGroupRef.current) {
              scene.remove(modelGroupRef.current);
              disposeObject3D(modelGroupRef.current);
            }

            scene.add(parsedGroup);
            modelGroupRef.current = parsedGroup;

            fitCameraToObject(parsedGroup, camera, controls);
            setLoadResult({
              content: trimmedLdr,
              status: "ready",
              error: null,
            });
            onLoadError?.(null);
          },
          (err) => {
            if (cancelled) return;
            const msg =
              err instanceof Error
                ? err.message
                : "Không thể phân tích cú pháp file .ldr hoặc thiếu part LDraw.";
            setLoadResult({
              content: trimmedLdr,
              status: "error",
              error: msg,
            });
            onLoadError?.(msg);
          }
        );
      } catch (err) {
        if (cancelled) return;
        const msg =
          err instanceof Error
            ? err.message
            : "Lỗi khởi tạo LDrawLoader khi tải mô hình 3D.";
        setLoadResult({
          content: trimmedLdr,
          status: "error",
          error: msg,
        });
        onLoadError?.(msg);
      }
    };

    void loadModel();

    return () => {
      cancelled = true;
    };
  }, [trimmedLdr, partsLibraryPath, onLoadError]);

  return (
    <div
      className={`relative w-full h-full overflow-hidden rounded-2xl border border-slate-200 bg-[#f3f5f8] shadow-inner ${className}`}
    >
      <div ref={containerRef} className="w-full h-full" />

      {/* Top-left HUD badge */}
      <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200/80 bg-white/90 px-3 py-1 text-xs font-medium text-slate-700 shadow-sm backdrop-blur-sm">
          <span
            className={`h-2 w-2 rounded-full ${
              status === "loading"
                ? "animate-pulse bg-amber-500"
                : status === "error"
                ? "bg-red-500"
                : "bg-emerald-500"
            }`}
          />
          {status === "loading"
            ? "Đang tải part LDraw..."
            : status === "error"
            ? "Lỗi render mô hình"
            : "3D Studio Ready · 1 ô lưới = 1 stud"}
        </span>
      </div>

      {/* Top-right Viewport Controls */}
      <div className="absolute top-3 right-3 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => setShowGrid((prev) => !prev)}
          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium shadow-sm backdrop-blur-sm transition ${
            showGrid
              ? "border-slate-300 bg-white/95 text-slate-800 hover:bg-white"
              : "border-slate-200 bg-white/70 text-slate-500 hover:bg-white"
          }`}
          title="Bật/tắt lưới tọa độ"
        >
          Lưới tọa độ
        </button>
        <button
          type="button"
          onClick={() => setAutoRotate((prev) => !prev)}
          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium shadow-sm backdrop-blur-sm transition ${
            autoRotate
              ? "border-blue-300 bg-blue-50/95 text-blue-700 hover:bg-blue-100"
              : "border-slate-200 bg-white/90 text-slate-700 hover:bg-white"
          }`}
          title="Tự động xoay mô hình"
        >
          {autoRotate ? "Đang xoay" : "Tự xoay"}
        </button>
        <button
          type="button"
          onClick={handleResetView}
          className="rounded-lg border border-slate-200 bg-white/90 px-2.5 py-1.5 text-xs font-medium text-slate-700 shadow-sm backdrop-blur-sm transition hover:bg-white"
          title="Đưa camera về góc nhìn mặc định"
        >
          Đặt lại góc nhìn
        </button>
      </div>

      {/* Bottom-left Interaction Hint */}
      <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg bg-white/80 px-2.5 py-1 text-[11px] text-slate-500 backdrop-blur-sm">
        Kéo chuột trái: Xoay · Cuộn: Phóng to/thu nhỏ · Chuột phải: Di chuyển
      </div>

      {/* Loading Overlay */}
      {status === "loading" && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-100/40 backdrop-blur-[1px]">
          <div className="flex items-center gap-2.5 rounded-xl border border-slate-200 bg-white px-4 py-2.5 text-sm font-medium text-slate-700 shadow-md">
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-blue-600" />
            Đang dựng mô hình LEGO 3D...
          </div>
        </div>
      )}

      {/* Error Overlay */}
      {status === "error" && errorMessage && (
        <div className="absolute inset-0 flex items-center justify-center bg-slate-900/10 p-6 backdrop-blur-[2px]">
          <div className="max-w-md rounded-xl border border-red-200 bg-white p-4 text-sm text-red-700 shadow-lg">
            <p className="font-semibold text-red-800">
              Không thể render mô hình .ldr
            </p>
            <p className="mt-1 text-xs leading-relaxed text-red-600">
              {errorMessage}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
