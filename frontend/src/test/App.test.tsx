import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeAll } from "vitest";
import App from "../App";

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
