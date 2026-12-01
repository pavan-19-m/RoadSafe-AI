import { useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

export function VehicleScene({ reducedMotion = false }: { reducedMotion?: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const scanRingRef = useRef<THREE.Mesh>(null);

  useFrame((state) => {
    const t = state.clock.getElapsedTime();
    if (groupRef.current && !reducedMotion) {
      groupRef.current.position.y = Math.sin(t * 1.4) * 0.015;
    }
    if (scanRingRef.current && !reducedMotion) {
      const s = 1 + ((t * 0.45) % 1) * 2.4;
      scanRingRef.current.scale.set(s, s, 1);
      const mat = scanRingRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = Math.max(0, 0.35 * (1 - ((t * 0.45) % 1)));
    }
  });

  const wheelPositions: Array<[number, number, number]> = [
    [-0.86, 0.32, 1.35],
    [0.86, 0.32, 1.35],
    [-0.86, 0.32, -1.35],
    [0.86, 0.32, -1.35],
  ];

  return (
    <group ref={groupRef} position={[0, 0, 0]}>
      {/* Lower aerodynamic chassis */}
      <mesh position={[0, 0.46, 0]} castShadow>
        <boxGeometry args={[1.82, 0.42, 4.3]} />
        <meshStandardMaterial color="#18181b" metalness={0.85} roughness={0.22} />
      </mesh>

      {/* Sculpted hood */}
      <mesh position={[0, 0.66, 1.05]} rotation={[0.08, 0, 0]} castShadow>
        <boxGeometry args={[1.72, 0.14, 1.75]} />
        <meshStandardMaterial color="#27272a" metalness={0.88} roughness={0.18} />
      </mesh>

      {/* Cabin / glasshouse */}
      <mesh position={[0, 0.92, -0.25]} castShadow>
        <boxGeometry args={[1.48, 0.48, 2.05]} />
        <meshStandardMaterial color="#09090b" metalness={0.95} roughness={0.08} />
      </mesh>

      {/* Roofline taper */}
      <mesh position={[0, 1.15, -0.28]}>
        <boxGeometry args={[1.36, 0.06, 1.65]} />
        <meshStandardMaterial color="#27272a" metalness={0.85} roughness={0.2} />
      </mesh>

      {/* Front LED lightbar */}
      <mesh position={[0, 0.56, 2.16]}>
        <boxGeometry args={[1.56, 0.045, 0.04]} />
        <meshStandardMaterial color="#f4f4f5" emissive="#e4e4e7" emissiveIntensity={2.2} />
      </mesh>

      {/* Rear electric-red lightbar */}
      <mesh position={[0, 0.64, -2.16]}>
        <boxGeometry args={[1.64, 0.05, 0.04]} />
        <meshStandardMaterial color="#ef4444" emissive="#dc2626" emissiveIntensity={3.0} />
      </mesh>

      {/* Wheels + alloy hubs */}
      {wheelPositions.map((pos, idx) => (
        <group key={idx} position={pos}>
          <mesh rotation={[0, 0, Math.PI / 2]} castShadow>
            <cylinderGeometry args={[0.33, 0.33, 0.24, 24]} />
            <meshStandardMaterial color="#09090b" roughness={0.8} metalness={0.2} />
          </mesh>
          <mesh rotation={[0, 0, Math.PI / 2]}>
            <cylinderGeometry args={[0.2, 0.2, 0.25, 16]} />
            <meshStandardMaterial color="#71717a" metalness={0.9} roughness={0.25} />
          </mesh>
        </group>
      ))}

      {/* Ground AI sensor pulse ring */}
      <mesh ref={scanRingRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.02, 0]}>
        <ringGeometry args={[1.6, 1.66, 64]} />
        <meshBasicMaterial color="#dc2626" transparent opacity={0.28} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}
