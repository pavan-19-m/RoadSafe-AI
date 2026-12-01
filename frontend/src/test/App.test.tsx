import { render, screen } from "@testing-library/react";
import { describe, it, expect } from "vitest";
import App from "../App";

describe("RoadSafe AI Frontend", () => {
  it("renders public landing page at root", async () => {
    render(<App />);
    expect(
      await screen.findByText(/Understanding Road Accidents Through Artificial Intelligence/i)
    ).toBeInTheDocument();
  });
});
