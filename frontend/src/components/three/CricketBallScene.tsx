import { Suspense, useRef, useMemo } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Sphere, MeshDistortMaterial, Float, Stars } from '@react-three/drei';
import * as THREE from 'three';
import { useReducedMotion } from 'framer-motion';

function CricketBall() {
  const meshRef = useRef<THREE.Mesh>(null!);
  const seamRef = useRef<THREE.Mesh>(null!);
  const { pointer } = useThree();
  const prefersReduced = useReducedMotion();

  useFrame((state) => {
    if (prefersReduced) return;
    const t = state.clock.getElapsedTime();
    meshRef.current.rotation.y = t * 0.18;
    meshRef.current.rotation.x = Math.sin(t * 0.12) * 0.15;
    // Pointer parallax
    meshRef.current.position.x = pointer.x * 0.4;
    meshRef.current.position.y = pointer.y * 0.3;
  });

  // Seam ring geometry
  const seamGeometry = useMemo(() => {
    const curve = new THREE.TorusGeometry(1.08, 0.018, 8, 80);
    return curve;
  }, []);

  return (
    <Float speed={1.2} rotationIntensity={0.1} floatIntensity={0.3}>
      <group ref={meshRef}>
        {/* Main ball */}
        <Sphere args={[1, 64, 64]}>
          <MeshDistortMaterial
            color="#C0392B"
            roughness={0.25}
            metalness={0.1}
            distort={0.04}
            speed={1}
          />
        </Sphere>

        {/* Primary seam */}
        <mesh geometry={seamGeometry} rotation={[0, 0, Math.PI / 8]}>
          <meshStandardMaterial color="#F5C842" roughness={0.4} metalness={0.2} />
        </mesh>

        {/* Cross seam */}
        <mesh geometry={seamGeometry} rotation={[Math.PI / 2, Math.PI / 8, 0]}>
          <meshStandardMaterial color="#F5C842" roughness={0.4} metalness={0.2} />
        </mesh>

        {/* Glow halo */}
        <Sphere args={[1.15, 32, 32]}>
          <meshStandardMaterial
            color="#F0614A"
            transparent
            opacity={0.04}
            side={THREE.BackSide}
          />
        </Sphere>
      </group>

      {/* Platform reflection */}
      <mesh position={[0, -1.8, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[2.5, 64]} />
        <meshStandardMaterial color="#34D87E" transparent opacity={0.04} />
      </mesh>
    </Float>
  );
}

function AnalyticsMarkers() {
  const prefersReduced = useReducedMotion();
  const groupRef = useRef<THREE.Group>(null!);

  useFrame((state) => {
    if (prefersReduced || !groupRef.current) return;
    groupRef.current.rotation.y = state.clock.getElapsedTime() * 0.08;
  });

  const markers = [
    { pos: [2.2, 0.6, 0] as [number,number,number],   label: '94.2 km/h'  },
    { pos: [-2.1, 0.3, 0.5] as [number,number,number], label: 'Outswing'   },
    { pos: [1.8, -0.8, 0.3] as [number,number,number], label: '14.8°'      },
  ];

  return (
    <group ref={groupRef}>
      {markers.map((m, i) => (
        <mesh key={i} position={m.pos}>
          <sphereGeometry args={[0.04, 8, 8]} />
          <meshStandardMaterial color="#5EADF5" emissive="#5EADF5" emissiveIntensity={2} />
        </mesh>
      ))}
    </group>
  );
}

function SceneLights() {
  return (
    <>
      <ambientLight intensity={0.3} />
      <directionalLight position={[5, 8, 5]} intensity={1.2} color="#DDE8F8" />
      <pointLight position={[-4, 2, -2]} intensity={0.8} color="#5EADF5" />
      <pointLight position={[3, -2, 3]}  intensity={0.5} color="#34D87E" />
    </>
  );
}

export default function CricketBallScene() {
  return (
    <div className="w-full h-full" aria-hidden="true">
      <Suspense fallback={
        <div className="w-full h-full flex items-center justify-center">
          <div className="w-32 h-32 rounded-full bg-ball/20 animate-pulse" />
        </div>
      }>
        <Canvas
          camera={{ position: [0, 0, 4.5], fov: 45 }}
          gl={{ antialias: true, alpha: true }}
          dpr={[1, 1.5]}
        >
          <SceneLights />
          <Stars radius={60} depth={50} count={800} factor={2} fade speed={0.5} />
          <CricketBall />
          <AnalyticsMarkers />
        </Canvas>
      </Suspense>
    </div>
  );
}
