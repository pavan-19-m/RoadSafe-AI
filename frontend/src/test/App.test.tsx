import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi, beforeAll } from "vitest";
import { MemoryRouter } from "react-router-dom";
import App from "../App";
import { AuthProvider } from "../lib/auth";
import { LoginPage } from "../pages/LoginPage";
import { ShapReasoningReport, ShapReasoningData } from "../components/ShapReasoningReport";

beforeAll(() => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
});

describe("RoadSafe AI 3D Landing Page", () => {
  it("renders hero, Grad-CAM showcase, and model section without WebGL", async () => {
    render(<App />);
    expect(await screen.findByText(/Predicting Severity\./i)).toBeInTheDocument();
    expect(screen.getByText(/See what the model sees\./i)).toBeInTheDocument();
    expect(screen.getByText(/Four models\. One comparative study\./i)).toBeInTheDocument();
  });
});

describe("LoginPage & Authentication UI", () => {
  it("renders login form and toggles registration mode", () => {
    render(
      <MemoryRouter>
        <AuthProvider>
          <LoginPage />
        </AuthProvider>
      </MemoryRouter>
    );
    expect(screen.getByText("RoadSafe AI")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Sign In/i })).toBeInTheDocument();
    const registerBtn = screen.getByRole("button", { name: /Register Account/i });
    fireEvent.click(registerBtn);
    expect(screen.getByText(/Full Name/i)).toBeInTheDocument();
  });
});

describe("ShapReasoningReport Component", () => {
  it("renders all 8 human-readable reasoning sections (A-H)", () => {
    const sampleReport: ShapReasoningData = {
      A_predicted_severity: {
        predicted_class: "Serious",
        probabilities: { Minor: 0.22, Serious: 0.65, Fatal: 0.13 },
        model_name: "Proposed HAKA",
        model_type: "haka",
        scope: "Local Prediction",
      },
      B_main_factors_influencing_prediction: {
        concise_rationale: "Proposed HAKA assigned Serious (65.0%).",
        factors: [
          {
            feature: "light conditions Darkness - lights lit",
            summary: "Feature 'light conditions' increases Serious likelihood (+0.1420).",
            direction: "increases",
            raw_value: 0.142,
          },
        ],
      },
      C_driver_related_factors: ["Not available in the input data."],
      D_road_related_factors: ["Road surface: Dry."],
      E_environmental_factors: ["Lighting: Darkness - lights lit."],
      F_vehicle_and_safety_factors: {
        vehicle_factors: ["Vehicles involved: 2."],
        safety_equipment_factors: ["Helmet and seatbelt usage: Not available in the input data."],
      },
      G_what_the_model_cannot_determine: [
        "SHAP explains model behavior, not actual accident causation.",
      ],
      H_technical_explanation: {
        explainer: "KernelExplainer",
        raw_shap_values: [{ feature: "light_conditions", shap_value: 0.142 }],
      },
    };

    render(<ShapReasoningReport report={sampleReport} />);
    expect(screen.getAllByText(/Proposed HAKA/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/B\. Main Factors Influencing the Prediction/i)).toBeInTheDocument();
    expect(screen.getByText(/C\. Driver-Related Factors/i)).toBeInTheDocument();
    expect(screen.getByText(/D\. Road-Related Factors/i)).toBeInTheDocument();
    expect(screen.getByText(/E\. Environmental Factors/i)).toBeInTheDocument();
    expect(screen.getByText(/F\. Vehicle and Safety Factors/i)).toBeInTheDocument();
    expect(screen.getByText(/G\. What the Model Cannot Determine/i)).toBeInTheDocument();
    expect(screen.getByText(/H\. Technical Explanation/i)).toBeInTheDocument();
  });
});
