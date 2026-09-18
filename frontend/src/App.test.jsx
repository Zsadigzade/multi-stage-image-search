import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import App from "./App";
import { retrieveText, getStats } from "./services/api";

vi.mock("./services/api", () => ({
  retrieveText: vi.fn(),
  retrieveImage: vi.fn(),
  retrieveImageUrl: vi.fn(),
  retrieveSimilar: vi.fn(),
  getHeatmap: vi.fn(),
  heatmapDownload: vi.fn(async () => null),
  getStats: vi.fn(),
  subscribeModelStatus: () => () => {},
  modelStatusSnapshot: () => NO_DOWNLOADS,
}));

const NO_DOWNLOADS = [];

const STATS = {
  indexed_images: 5000,
  retrieval_model: "ViT-B/32",
  image_query_model: "facebook/dinov2-base",
  image_query_space: "dinov2",
  score_anchors: {
    text: { floor: 0.27, ceiling: 0.35 },
    image: { floor: 0.66, ceiling: 0.95 },
  },
};

const RESULTS = {
  results: [
    {
      image_id: "img0",
      filename: "img0.jpg",
      retrieval_score: 0.31,
      rerank_score: 0.31,
      thumbnail_url: "/media/thumbnails/img0.jpg",
      full_url: "/media/images/img0.jpg",
    },
  ],
  total_candidates: 50,
  retrieval_ms: 40,
  rerank_ms: 0.2,
  total_ms: 40.5,
  query: "a dog",
};

function renderApp() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <App />
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  getStats.mockResolvedValue(STATS);
  retrieveText.mockResolvedValue(RESULTS);
});

describe("App composes the extracted pieces", () => {
  // jsdom does no layout, so this pins the class that fixed it. A flex item's minimum
  // width defaults to its content's, and the search input's intrinsic width made the
  // header 12 px wider than a 407 px phone, clipping the camera button behind a
  // horizontal scrollbar. Measured in Chrome: scrollWidth 419 before, 407 after.
  it("lets the header search bar shrink to a phone's width", async () => {
    renderApp();

    const input = await screen.findByPlaceholderText("Search images…");
    const slot = input.closest("header div.flex-1");

    expect(slot).toHaveClass("min-w-0");
  });

  it("opens on the empty state, with no mode chip and no results", async () => {
    renderApp();

    expect(await screen.findByTestId("empty-state")).toBeInTheDocument();
    expect(screen.queryByTestId("mode-chip")).not.toBeInTheDocument();
    expect(screen.queryByTestId("pipeline-stats")).not.toBeInTheDocument();
  });

  it("runs an example query and shows the mode chip and stage panel", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(await screen.findByRole("button", { name: "giraffe" }));

    expect(await screen.findByTestId("mode-chip")).toHaveTextContent(
      "Searching by text query",
    );
    expect(await screen.findByTestId("pipeline-stats")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "1 matches for giraffe" }),
    ).toBeInTheDocument();
    expect(retrieveText).toHaveBeenCalledWith("giraffe", 24, null);
  });

  it("names CLIP as stage 1 for a text query", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(await screen.findByRole("button", { name: "giraffe" }));

    expect(await screen.findByTestId("pipeline-stats")).toHaveTextContent(
      "CLIP ViT-B/32",
    );
  });

  it("says a text score is a cosine in a measured band, not a percentage", async () => {
    const user = userEvent.setup();
    renderApp();

    await user.click(await screen.findByRole("button", { name: "giraffe" }));

    const note = await screen.findByTestId("score-note");
    expect(note).toHaveTextContent("not a percentage");
    expect(note).toHaveTextContent("0.27");
    expect(note).toHaveTextContent("0.35");
  });

  it("reports an error rather than an empty grid when the search fails", async () => {
    retrieveText.mockRejectedValue(
      Object.assign(new Error("boom"), { response: { status: 500 } }),
    );
    const user = userEvent.setup();
    renderApp();

    await user.click(await screen.findByRole("button", { name: "giraffe" }));

    await waitFor(() =>
      expect(
        document.querySelector('[data-testid^="error-"]'),
      ).toBeInTheDocument(),
    );
    expect(screen.queryByTestId("pipeline-stats")).not.toBeInTheDocument();
  });
});
