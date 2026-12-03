import { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { VehicleScene } from "./VehicleScene";

function HighwayEnvironment({ reducedMotion }: { reducedMotion: boolean }) {
  const dashesRef = useRef<THREE.Group>(null);
  const camRig = useRef({ x: 0, y: 0 });

  const dashPositions = useMemo(() => {
    const arr: number[] = [];
    for (let i = -30; i <= 30; i += 4) arr.push(i);
    return arr;
  }, []);

  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if (dashesRef.current && !reducedMotion) {
      dashesRef.current.position.z = (t * 6.5) % 4;
    }
    const targetX = reducedMotion ? 0 : state.pointer.x * 0.55;
    const targetY = reducedMotion ? 0 : state.pointer.y * 0.25;
    camRig.current.x += (targetX - camRig.current.x) * 0.04;
    camRig.current.y += (targetY - camRig.current.y) * 0.04;

    state.camera.position.x = 2.6 + camRig.current.x;
    state.camera.position.y = 1.65 + camRig.current.y;
    state.camera.lookAt(0, 0.55, -2.5);
  });

  return (
    <>
      <color attach="background" args={["#101820"]} />
      <fog attach="fog" args={["#101820", 10, 38]} />

      <ambientLight intensity={0.45} />
      <directionalLight position={[5, 8, 6]} intensity={1.4} color="#e4e4e7" />
      <pointLight position={[0, 1.2, -3.5]} intensity={3.2} distance={10} color="#dc2626" />
      <pointLight position={[-3, 2, 4]} intensity={1.1} color="#a1a1aa" />

      {/* Dark asphalt road surface */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, -5]}>
        <planeGeometry args={[12, 80]} />
        <meshStandardMaterial color="#111113" roughness={0.65} metalness={0.25} />
      </mesh>

      {/* Outer road edge lines */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[-4.2, 0.01, -5]}>
        <planeGeometry args={[0.08, 80]} />
        <meshBasicMaterial color="#3f3f46" />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[4.2, 0.01, -5]}>
        <planeGeometry args={[0.08, 80]} />
        <meshBasicMaterial color="#3f3f46" />
      </mesh>

      {/* Subtle red telemetry guide rails */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[-4.35, 0.012, -5]}>
        <planeGeometry args={[0.03, 80]} />
        <meshBasicMaterial color="#991b1b" />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[4.35, 0.012, -5]}>
        <planeGeometry args={[0.03, 80]} />
        <meshBasicMaterial color="#991b1b" />
      </mesh>

      {/* Animated center lane markings */}
      <group ref={dashesRef}>
        {dashPositions.map((z) => (
          <mesh key={z} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.012, z]}>
            <planeGeometry args={[0.1, 1.8]} />
            <meshBasicMaterial color="#71717a" />
          </mesh>
        ))}
      </group>

      <VehicleScene reducedMotion={reducedMotion} />
    </>
  );
}

export function RoadScene({ reducedMotion = false }: { reducedMotion?: boolean }) {
  return (
    <Canvas
      dpr={[1, 1.5]}
      camera={{ position: [2.6, 1.65, 5.4], fov: 44 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      className="h-full w-full"
    >
      <HighwayEnvironment reducedMotion={reducedMotion} />
    </Canvas>
  );
}
