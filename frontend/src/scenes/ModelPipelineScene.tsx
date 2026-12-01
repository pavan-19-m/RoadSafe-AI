import { useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, Line } from "@react-three/drei";
import * as THREE from "three";

const STAGES = [
  { label: "ACCIDENT DATA", pos: [-5.5, 0.2, 0] as [number, number, number], accent: false },
  { label: "PREPROCESSING", pos: [-3.3, -0.35, 0.4] as [number, number, number], accent: false },
  { label: "REPRESENTATION", pos: [-1.1, 0.35, -0.3] as [number, number, number], accent: false },
  { label: "HYBRID AI (HAKA)", pos: [1.1, -0.15, 0.2] as [number, number, number], accent: true },
  { label: "PREDICTION", pos: [3.3, 0.3, -0.2] as [number, number, number], accent: false },
  { label: "EXPLAINABILITY", pos: [5.5, -0.1, 0] as [number, number, number], accent: true },
];

function PipelineNodes({ reducedMotion }: { reducedMotion: boolean }) {
  const pulseRef = useRef<THREE.Mesh>(null);
  const points = STAGES.map((s) => new THREE.Vector3(...s.pos));

  useFrame((state) => {
    if (!pulseRef.current || reducedMotion) return;
    const t = (state.clock.getElapsedTime() * 0.22) % 1;
    const idx = Math.min(Math.floor(t * (points.length - 1)), points.length - 2);
    const localT = t * (points.length - 1) - idx;
    pulseRef.current.position.lerpVectors(points[idx], points[idx + 1], localT);
  });

  return (
    <>
      <color attach="background" args={["#09090b"]} />
      <ambientLight intensity={0.6} />
      <pointLight position={[0, 3, 4]} intensity={2} color="#e4e4e7" />
      <pointLight position={[1.1, 1, 2]} intensity={2.5} color="#dc2626" />

      <Line points={points} color="#3f3f46" lineWidth={1.5} />

      {STAGES.map((s) => (
        <group key={s.label} position={s.pos}>
          <mesh>
            <octahedronGeometry args={[s.accent ? 0.34 : 0.26, 1]} />
            <meshStandardMaterial
              color={s.accent ? "#dc2626" : "#27272a"}
              emissive={s.accent ? "#991b1b" : "#18181b"}
              emissiveIntensity={s.accent ? 1.4 : 0.4}
              metalness={0.7}
              roughness={0.25}
            />
          </mesh>
          <Html center distanceFactor={10} position={[0, -0.62, 0]}>
            <div className="whitespace-nowrap rounded border border-zinc-800 bg-zinc-950/90 px-2 py-0.5 text-[10px] font-semibold tracking-wider text-zinc-200">
              {s.label}
            </div>
          </Html>
        </group>
      ))}

      <mesh ref={pulseRef} position={STAGES[0].pos}>
        <sphereGeometry args={[0.11, 16, 16]} />
        <meshBasicMaterial color="#ef4444" />
      </mesh>
    </>
  );
}

export function ModelPipelineScene({ reducedMotion = false }: { reducedMotion?: boolean }) {
  return (
    <Canvas
      dpr={[1, 1.5]}
      camera={{ position: [0, 0.6, 8.2], fov: 42 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      className="h-full w-full"
    >
      <PipelineNodes reducedMotion={reducedMotion} />
    </Canvas>
  );
}
