import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { BatchPredictionPage } from "../pages/BatchPredictionPage";

afterEach(() => vi.unstubAllGlobals());

it("submits one background job and reads a second results page", async () => {
  const request = vi.fn(async (url: string) => {
    if (url.includes("include_shap=false")) return Response.json({ job_id: "test-batch" });
    if (url.includes("/results")) {
      const second = url.includes("offset=100");
      return Response.json({ predictions: [{ row_index: second ? 100 : 0, predicted_severity: second ? "Serious" : "Minor" }] });
    }
    return Response.json({ status: "COMPLETED", processed_rows: 10000, total_rows: 10000, model_version: 2 });
  });
  vi.stubGlobal("fetch", request);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
    <BatchPredictionPage />
  </QueryClientProvider>);
  fireEvent.change(screen.getByLabelText("Choose CSV or Excel File"), {
    target: { files: [new File(["hour\n12"], "unseen.csv", { type: "text/csv" })] },
  });
  fireEvent.click(screen.getByRole("button", { name: "Run Batch Prediction" }));
  expect(await screen.findByText("Minor", { exact: true })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Export CSV" })).toHaveAttribute("href", "/api/v1/predictions/batch-jobs/test-batch/export");
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(await screen.findByText("Serious", { exact: true })).toBeInTheDocument();
  await waitFor(() => expect(request.mock.calls.filter(([url]) => url.includes("include_shap=false"))).toHaveLength(1));
});
