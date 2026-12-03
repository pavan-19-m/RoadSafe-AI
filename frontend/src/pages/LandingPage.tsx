import { Navbar } from "../components/landing/Navbar";
import { HeroSection } from "../components/landing/HeroSection";
import { ProblemSection } from "../components/landing/ProblemSection";
import { FeatureSection } from "../components/landing/FeatureSection";
import { AIVisualization } from "../components/landing/AIVisualization";
import { GradCAMShowcase } from "../components/landing/GradCAMShowcase";
import { ModelSection } from "../components/landing/ModelSection";
import { ResearchSection } from "../components/landing/ResearchSection";
import { ImpactSection } from "../components/landing/ImpactSection";
import { FinalCTA } from "../components/landing/FinalCTA";
import { Footer } from "../components/landing/Footer";

export function LandingPage() {
  return (
    <div className="min-h-screen bg-[#101820] text-[#F2F4F5]">
      <Navbar />
      <main>
        <HeroSection />
        <ProblemSection />
        <FeatureSection />
        <AIVisualization />
        <GradCAMShowcase />
        <ModelSection />
        <ResearchSection />
        <ImpactSection />
        <FinalCTA />
      </main>
      <Footer />
    </div>
  );
}
