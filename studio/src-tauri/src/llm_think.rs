// Streaming `<think>...</think>` splitter for providers that put reasoning in `content`.

pub struct ThinkSplitter {
    buffer: String,
    in_think: bool,
}

impl Default for ThinkSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkSplitter {
    pub fn new() -> Self {
        Self { buffer: String::new(), in_think: false }
    }

    /// Feed a content delta and return ordered `(kind, text)` where kind is
    /// `reasoning` or `content`. Partial tags at the end are buffered across chunks.
    pub fn push(&mut self, chunk: &str) -> Vec<(String, String)> {
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        loop {
            if self.in_think {
                if let Some(pos) = self.buffer.find("</think>") {
                    push(&mut out, "reasoning", &self.buffer[..pos]);
                    self.buffer.drain(..pos + 8);
                    self.in_think = false;
                    continue;
                }
                let keep = suffix_prefix(&self.buffer, "</think>");
                let split = self.buffer.len() - keep;
                if split > 0 {
                    push(&mut out, "reasoning", &self.buffer[..split]);
                    self.buffer.drain(..split);
                }
                break;
            }
            if let Some(pos) = self.buffer.find("<think>") {
                push(&mut out, "content", &self.buffer[..pos]);
                self.buffer.drain(..pos + 7);
                self.in_think = true;
                continue;
            }
            let keep = suffix_prefix(&self.buffer, "<think>");
            let split = self.buffer.len() - keep;
            if split > 0 {
                push(&mut out, "content", &self.buffer[..split]);
                self.buffer.drain(..split);
            }
            break;
        }
        out
    }

    pub fn finish(&mut self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if !self.buffer.is_empty() {
            let kind = if self.in_think { "reasoning" } else { "content" };
            let text = std::mem::take(&mut self.buffer);
            out.push((kind.to_string(), text));
        }
        self.in_think = false;
        out
    }
}

fn push(out: &mut Vec<(String, String)>, kind: &str, text: &str) {
    if !text.is_empty() {
        out.push((kind.to_string(), text.to_string()));
    }
}

fn suffix_prefix(buffer: &str, tag: &str) -> usize {
    let bytes = buffer.as_bytes();
    let tag = tag.as_bytes();
    for len in (1..=tag.len().min(bytes.len())).rev() {
        if bytes[bytes.len() - len..] == tag[..len] {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_across_chunk_boundaries() {
        let mut splitter = ThinkSplitter::new();
        let mut events = Vec::new();
        for chunk in ["<thi", "nk>half", " of the", " thought</th", "ink>Ans", "wer"] {
            events.extend(splitter.push(chunk));
        }
        events.extend(splitter.finish());
        let reasoning: String = events
            .iter()
            .filter(|(kind, _)| kind == "reasoning")
            .map(|(_, text)| text.as_str())
            .collect();
        let content: String = events
            .iter()
            .filter(|(kind, _)| kind == "content")
            .map(|(_, text)| text.as_str())
            .collect();
        assert_eq!(reasoning, "half of the thought");
        assert_eq!(content, "Answer");
    }

    #[test]
    fn plain_content_is_unchanged() {
        let mut splitter = ThinkSplitter::new();
        let mut events = splitter.push("Hello < world");
        events.extend(splitter.finish());
        assert_eq!(events, vec![("content".into(), "Hello < world".into())]);
    }

    #[test]
    fn unclosed_think_flushes_as_reasoning() {
        let mut splitter = ThinkSplitter::new();
        let mut events = splitter.push("<think>still thinking");
        events.extend(splitter.finish());
        assert_eq!(events, vec![("reasoning".into(), "still thinking".into())]);
    }
}
