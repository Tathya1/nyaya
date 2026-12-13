export type Passage = {
  id: string;
  article: string;
  citation: string;
  title: string;
  text: string;
  score: number | null;
};

export type ToolCall = { tool: string | null; args?: Record<string, unknown> };

export type AskResult = {
  question: string;
  answer: string;
  answerable: boolean | null;
  citations: string[];
  unsupported_citations: string[];
  passages: Passage[];
  mode: "single" | "agent";
  steps: number;
  tool_calls: ToolCall[];
  prompt_tokens: number;
  completion_tokens: number;
  seconds: number;
};

export type Article = { article: string; title: string; passages: Passage[] };
