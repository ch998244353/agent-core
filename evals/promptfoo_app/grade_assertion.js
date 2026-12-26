/**
 * Promptfoo custom JavaScript assertion reading deterministic sandbox grade metadata
 * produced by `agent_provider.py`.
 */
module.exports = (output, context) => {
  const m = (context && context.providerResponse && context.providerResponse.metadata) || {};
  const passed = Boolean(m.passed);
  const score = typeof m.score === 'number' ? m.score : (passed ? 1 : 0);
  const tools = Array.isArray(m.tools_used) ? m.tools_used.join(', ') : '';
  const tags = Array.isArray(m.failure_tags) && m.failure_tags.length ? ` | tags=${m.failure_tags.join(',')}` : '';
  return {
    pass: passed,
    score,
    reason: `[${m.task_id || ''}] ${m.explanation || 'no explanation'} | steps=${m.steps ?? '?'} | dur=${m.duration_ms ?? '?'}ms | tools=[${tools}]${tags}`,
  };
};
