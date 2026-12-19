import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';

const DYNAMIC_FLAG = '__kyivDynamic';

/** Marks one or more objects (and their entire subtrees) as dynamic so batching and culling skip them. */
export function markDynamic(...objs: (THREE.Object3D | null | undefined)[]): void {
  for (let i = 0; i < objs.length; i++) {
    const obj = objs[i];
    if (obj) {
      obj.userData[DYNAMIC_FLAG] = true;
    }
  }
}

function hasDynamicAncestor(obj: THREE.Object3D): boolean {
  let cur: THREE.Object3D | null = obj;
  while (cur) {
    if (cur.userData[DYNAMIC_FLAG]) return true;
    cur = cur.parent;
  }
  return false;
}

interface CullingEntry {
  mesh: THREE.Mesh;
  cx: number;
  cy: number;
  cz: number;
  groundShowDist: number;
  aerialShowDist: number;
  hysteresis: number;
  visible: boolean;
  /** Low-height static batched tiles expand their range when high up so the horizon stays rich. */
  isBatchedLowTile?: boolean;
}

export interface SceneOptimizerHandle {
  mergedSourceCount: number;
  batchedMeshCount: number;
  culledCandidateCount: number;
  update: (cameraPos: THREE.Vector3) => void;
  dispose: () => void;
}

export interface OptimizeSceneOptions {
  /** Root object names whose static opaque meshes may be safely merged into spatial tiles. */
  batchRootNames: string[];
  /** Root object names whose remaining small/medium static meshes may be distance-culled. */
  cullRootNames?: string[];
  /** Root object names treated as skyline/terrain silhouettes that must never be culled as whole tiles. */
  alwaysVisibleTileRoots?: string[];
  /** Spatial tile size (meters) for merged static chunks so frustum culling stays tight. */
  tileSize?: number;
  /** Disable castShadow on meshes whose largest world bounding dimension is below this size. */
  minShadowCastSize?: number;
  /** Disable receiveShadow on tiny meshes below this size. */
  minShadowReceiveSize?: number;
}

interface BucketEntry {
  material: THREE.Material;
  castShadow: boolean;
  receiveShadow: boolean;
  isAlwaysVisibleTile: boolean;
  meshes: THREE.Mesh[];
}

/** Fast world-space AABB using cached geometry.boundingBox instead of recursive Box3.setFromObject. */
function computeMeshWorldBox(mesh: THREE.Mesh, outBox: THREE.Box3): boolean {
  const geo = mesh.geometry;
  if (!geo || !geo.attributes.position) return false;
  if (!geo.boundingBox) {
    geo.computeBoundingBox();
  }
  if (!geo.boundingBox || geo.boundingBox.isEmpty()) return false;
  outBox.copy(geo.boundingBox).applyMatrix4(mesh.matrixWorld);
  return !outBox.isEmpty();
}

function normalizeForMerge(mesh: THREE.Mesh): THREE.BufferGeometry | null {
  const src = mesh.geometry;
  if (!src || !src.attributes.position) return null;

  let geo = src.clone();
  if (geo.index) {
    const nonIndexed = geo.toNonIndexed();
    geo.dispose();
    geo = nonIndexed;
  }
  geo.applyMatrix4(mesh.matrixWorld);

  if (!geo.attributes.normal) {
    geo.computeVertexNormals();
  }
  // Ensure consistent attribute set across merged geometries: keep position, normal, uv (add zero uv if missing)
  const posCount = geo.attributes.position.count;
  if (!geo.attributes.uv) {
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(posCount * 2), 2));
  }
  const keep = new Set(['position', 'normal', 'uv']);
  for (const name of Object.keys(geo.attributes)) {
    if (!keep.has(name)) {
      geo.deleteAttribute(name);
    }
  }
  // Drop morph attributes / groups that can prevent merging
  geo.clearGroups();
  return geo;
}

function canBatchMesh(mesh: THREE.Mesh, maxDim: number, maxSizeForTile: number): boolean {
  if (!mesh.visible) return false;
  if (
    (mesh as THREE.InstancedMesh).isInstancedMesh ||
    (mesh as THREE.SkinnedMesh).isSkinnedMesh
  ) {
    return false;
  }
  if (Array.isArray(mesh.material)) return false;
  const mat = mesh.material;
  if (!mat) return false;
  if (mat.transparent) return false;
  if ((mat as THREE.Material & { fog?: boolean }).fog === false) return false;
  // Skip custom shaders or clip-dependent / animated materials safely
  if ((mat as THREE.ShaderMaterial).isShaderMaterial) return false;
  if (hasDynamicAncestor(mesh)) return false;
  if (!Number.isFinite(maxDim) || maxDim <= 0 || maxDim > maxSizeForTile) return false;
  return true;
}

function getMaterialMergeKey(mat: THREE.Material): string {
  if (mat.transparent || mat.alphaTest > 0) return `u:${mat.uuid}`;
  if ((mat as THREE.MeshPhysicalMaterial).isMeshPhysicalMaterial) return `u:${mat.uuid}`;
  if ((mat as THREE.MeshStandardMaterial).isMeshStandardMaterial) {
    const std = mat as THREE.MeshStandardMaterial;
    // Skip any emissive or vertex-color material so runtime glow/color tweaks stay isolated
    if (std.emissiveIntensity !== 0 || std.emissiveMap || std.vertexColors) {
      return `u:${mat.uuid}`;
    }
    const r = Math.round(std.roughness * 100);
    const m = Math.round(std.metalness * 100);
    const env = Math.round(std.envMapIntensity * 100);
    const bs = std.bumpMap ? Math.round(std.bumpScale * 1000) : 0;
    const ns = std.normalMap ? `${Math.round(std.normalScale.x * 100)},${Math.round(std.normalScale.y * 100)}` : '0';
    return [
      'std',
      std.color.getHexString(),
      r,
      m,
      env,
      std.side,
      std.flatShading ? 1 : 0,
      std.wireframe ? 1 : 0,
      std.polygonOffset ? `${std.polygonOffsetFactor},${std.polygonOffsetUnits}` : '0',
      std.toneMapped ? 1 : 0,
      std.map ? std.map.uuid : '',
      std.bumpMap ? `${std.bumpMap.uuid}:${bs}` : '',
      std.normalMap ? `${std.normalMap.uuid}:${ns}` : '',
      std.roughnessMap ? std.roughnessMap.uuid : '',
      std.metalnessMap ? std.metalnessMap.uuid : '',
      std.aoMap ? std.aoMap.uuid : '',
    ].join('|');
  }
  if ((mat as THREE.MeshBasicMaterial).isMeshBasicMaterial) {
    const b = mat as THREE.MeshBasicMaterial;
    if (b.vertexColors) return `u:${mat.uuid}`;
    return [
      'bas',
      b.color.getHexString(),
      b.side,
      b.wireframe ? 1 : 0,
      b.polygonOffset ? `${b.polygonOffsetFactor},${b.polygonOffsetUnits}` : '0',
      b.toneMapped ? 1 : 0,
      b.map ? b.map.uuid : '',
    ].join('|');
  }
  return `u:${mat.uuid}`;
}

export function optimizeKyivScene(
  scene: THREE.Scene,
  options: OptimizeSceneOptions,
): SceneOptimizerHandle {
  const tileSize = options.tileSize ?? 160;
  const minShadowCastSize = options.minShadowCastSize ?? 0.8;
  const minShadowReceiveSize = options.minShadowReceiveSize ?? 0.55;
  const maxSizeForTile = tileSize * 1.15;
  const alwaysVisibleSet = new Set(options.alwaysVisibleTileRoots ?? ['KyivTerrain']);

  scene.updateMatrixWorld(true);

  const box = new THREE.Box3();
  const sizeVec = new THREE.Vector3();
  const centerVec = new THREE.Vector3();

  // 1. Global safe shadow pruning & transparent glass depthWrite optimization (fast cached-AABB pass)
  scene.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    if ((obj as THREE.InstancedMesh).isInstancedMesh) return;
    const mesh = obj as THREE.Mesh;
    const mat = Array.isArray(mesh.material) ? null : mesh.material;

    if (mat && mat.transparent && mat.opacity <= 0.45 && !(mat as THREE.SpriteMaterial).isSpriteMaterial) {
      mat.depthWrite = false;
      mesh.castShadow = false;
      mesh.receiveShadow = false;
      return;
    }
    if (mat && (mat as THREE.MeshBasicMaterial).isMeshBasicMaterial) {
      mesh.receiveShadow = false;
    }

    if (mesh.castShadow || mesh.receiveShadow) {
      if (!computeMeshWorldBox(mesh, box)) return;
      box.getSize(sizeVec);
      const maxDim = Math.max(sizeVec.x, sizeVec.y, sizeVec.z);
      if (mesh.castShadow && maxDim < minShadowCastSize) {
        mesh.castShadow = false;
      }
      if (mesh.receiveShadow && maxDim < minShadowReceiveSize) {
        mesh.receiveShadow = false;
      }
    }
  });

  // 2. Spatial static chunk batching on approved static roots
  const batchGroup = new THREE.Group();
  batchGroup.name = 'StaticBatchedWorld';
  const createdGeometries: THREE.BufferGeometry[] = [];
  const buckets = new Map<string, BucketEntry>();
  const cullingEntries: CullingEntry[] = [];
  let mergedSourceCount = 0;
  let batchedMeshCount = 0;

  for (const rootName of options.batchRootNames) {
    const rootObj = scene.getObjectByName(rootName);
    if (!rootObj) continue;
    const isAlwaysVisibleRoot = alwaysVisibleSet.has(rootName);

    rootObj.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      if (!computeMeshWorldBox(mesh, box)) return;
      box.getSize(sizeVec);
      const maxDim = Math.max(sizeVec.x, sizeVec.y, sizeVec.z);
      if (!canBatchMesh(mesh, maxDim, maxSizeForTile)) return;

      box.getCenter(centerVec);
      const tx = Math.floor(centerVec.x / tileSize);
      const tz = Math.floor(centerVec.z / tileSize);
      const mat = mesh.material as THREE.Material;
      const matKey = getMaterialMergeKey(mat);
      const key = `${matKey}|${mesh.castShadow ? 1 : 0}|${mesh.receiveShadow ? 1 : 0}|${tx}|${tz}|${isAlwaysVisibleRoot ? 1 : 0}`;
      let bucket = buckets.get(key);
      if (!bucket) {
        bucket = {
          material: mat,
          castShadow: mesh.castShadow,
          receiveShadow: mesh.receiveShadow,
          isAlwaysVisibleTile: isAlwaysVisibleRoot,
          meshes: [],
        };
        buckets.set(key, bucket);
      }
      bucket.meshes.push(mesh);
    });
  }

  for (const bucket of buckets.values()) {
    if (bucket.meshes.length < 2) continue;

    const geos: THREE.BufferGeometry[] = [];
    const mergedOriginals: THREE.Mesh[] = [];
    for (let i = 0; i < bucket.meshes.length; i++) {
      const m = bucket.meshes[i];
      const g = normalizeForMerge(m);
      if (!g) continue;
      geos.push(g);
      mergedOriginals.push(m);
    }

    if (geos.length < 2) {
      for (const g of geos) g.dispose();
      continue;
    }

    const merged = mergeGeometries(geos, false);
    for (const g of geos) g.dispose();
    if (!merged) continue;

    merged.computeBoundingSphere();
    merged.computeBoundingBox();
    createdGeometries.push(merged);

    const batchedMesh = new THREE.Mesh(merged, bucket.material);
    batchedMesh.castShadow = bucket.castShadow;
    batchedMesh.receiveShadow = bucket.receiveShadow;
    batchedMesh.matrixAutoUpdate = false;
    batchedMesh.updateMatrix();
    batchGroup.add(batchedMesh);

    // Low-height, non-skyline static chunks can be culled beyond fog range at street level,
    // while expanding to near-horizon distance when the player flies or climbs up high.
    if (!bucket.isAlwaysVisibleTile && merged.boundingBox && !merged.boundingBox.isEmpty()) {
      merged.boundingBox.getSize(sizeVec);
      const maxDim = Math.max(sizeVec.x, sizeVec.y, sizeVec.z);
      const heightY = sizeVec.y;
      if (heightY < 13.5 && maxDim < 185) {
        merged.boundingBox.getCenter(centerVec);
        cullingEntries.push({
          mesh: batchedMesh,
          cx: centerVec.x,
          cy: centerVec.y,
          cz: centerVec.z,
          groundShowDist: maxDim < 18 ? 460 : 880,
          aerialShowDist: maxDim < 18 ? 540 : 1850,
          hysteresis: 45,
          visible: true,
          isBatchedLowTile: true,
        });
      }
    }

    for (let i = 0; i < mergedOriginals.length; i++) {
      const orig = mergedOriginals[i];
      if (orig.parent) {
        orig.parent.remove(orig);
      }
    }
    mergedSourceCount += mergedOriginals.length;
    batchedMeshCount += 1;
  }

  if (batchedMeshCount > 0) {
    scene.add(batchGroup);
  }

  // 3. Altitude-aware distance culling for remaining small & medium static meshes.
  //    Major landmarks, tall buildings (height >= 12m), bridges, and towers (maxDim > 9.5m)
  //    stay visible at every altitude so aerial views and rooftops show the full Kyiv skyline.
  const cullRootNames = options.cullRootNames ?? options.batchRootNames;
  for (const rootName of cullRootNames) {
    const rootObj = scene.getObjectByName(rootName);
    if (!rootObj) continue;

    rootObj.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      if (!mesh.visible) return;
      if (
        (mesh as THREE.InstancedMesh).isInstancedMesh ||
        (mesh as THREE.SkinnedMesh).isSkinnedMesh
      ) {
        return;
      }
      if (hasDynamicAncestor(mesh)) return;
      if (!computeMeshWorldBox(mesh, box)) return;

      box.getSize(sizeVec);
      const maxDim = Math.max(sizeVec.x, sizeVec.y, sizeVec.z);
      const heightY = sizeVec.y;
      if (maxDim <= 0 || maxDim > 9.5 || heightY >= 12.0) return;

      box.getCenter(centerVec);
      let groundShowDist: number;
      let aerialShowDist: number;
      let hysteresis: number;
      if (maxDim < 0.65) {
        groundShowDist = 95;
        aerialShowDist = 60;
        hysteresis = 16;
      } else if (maxDim < 1.35) {
        groundShowDist = 155;
        aerialShowDist = 95;
        hysteresis = 18;
      } else if (maxDim <= 2.6) {
        groundShowDist = 240;
        aerialShowDist = 140;
        hysteresis = 22;
      } else if (maxDim <= 5.5) {
        groundShowDist = 360;
        aerialShowDist = 260;
        hysteresis = 28;
      } else {
        groundShowDist = 520;
        aerialShowDist = 390;
        hysteresis = 34;
      }

      // Slightly tighter distance culling on small/medium transparent overlays to curb GPU overdraw
      const mat = Array.isArray(mesh.material) ? null : mesh.material;
      if (mat && mat.transparent && !(mat as THREE.SpriteMaterial).isSpriteMaterial) {
        groundShowDist *= 0.72;
        aerialShowDist *= 0.65;
      }

      cullingEntries.push({
        mesh,
        cx: centerVec.x,
        cy: centerVec.y,
        cz: centerVec.z,
        groundShowDist,
        aerialShowDist,
        hysteresis,
        visible: true,
      });
    });
  }

  let lastCullX = Infinity;
  let lastCullY = Infinity;
  let lastCullZ = Infinity;

  const update = (cameraPos: THREE.Vector3) => {
    if (cullingEntries.length === 0) return;
    const mdx = cameraPos.x - lastCullX;
    const mdy = cameraPos.y - lastCullY;
    const mdz = cameraPos.z - lastCullZ;
    // Re-evaluate when camera moves >= 8m or shifts altitude >= 6m
    if (mdx * mdx + mdy * mdy + mdz * mdz < 64 && Math.abs(mdy) < 6) return;
    lastCullX = cameraPos.x;
    lastCullY = cameraPos.y;
    lastCullZ = cameraPos.z;

    const px = cameraPos.x;
    const py = cameraPos.y;
    const pz = cameraPos.z;
    // Smooth blend from street-level (<= 24m) to aerial view (>= 62m)
    const aerialBlend = py <= 24 ? 0 : py >= 62 ? 1 : (py - 24) / 38;

    for (let i = 0; i < cullingEntries.length; i++) {
      const e = cullingEntries[i];
      const dx = e.cx - px;
      const dz = e.cz - pz;
      const dy = e.cy - py;
      // For low batched tiles & aerial view, evaluate horizontal distance so high flight
      // still sees the city directly beneath and across the horizon cleanly.
      const distSq = e.isBatchedLowTile ? dx * dx + dz * dz : dx * dx + dy * dy + dz * dz;
      const showDist = e.groundShowDist + (e.aerialShowDist - e.groundShowDist) * aerialBlend;
      const showDistSq = showDist * showDist;
      const hideDist = showDist + e.hysteresis;
      const hideDistSq = hideDist * hideDist;

      if (e.visible && distSq > hideDistSq) {
        e.visible = false;
        e.mesh.visible = false;
      } else if (!e.visible && distSq < showDistSq) {
        e.visible = true;
        e.mesh.visible = true;
      }
    }
  };

  const dispose = () => {
    if (batchGroup.parent) {
      batchGroup.parent.remove(batchGroup);
    }
    for (let i = 0; i < createdGeometries.length; i++) {
      createdGeometries[i].dispose();
    }
    createdGeometries.length = 0;
  };

  return {
    mergedSourceCount,
    batchedMeshCount,
    culledCandidateCount: cullingEntries.length,
    update,
    dispose,
  };
}
