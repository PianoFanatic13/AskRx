export interface Citation {
  marker: number;
  setid: string;
  loinc_code: string | null;
  section_title_path: string;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  high_risk: boolean;
  thread_id: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
  citations?: Citation[];
}
