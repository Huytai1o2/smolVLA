// Use in both Log nodes on AI_output Success and Failure.
return JSON.stringify({
    inference_id: metadata.inference_id || null,
    requested: metadata.ai_action_vector || null,
    firmware_status: msg && typeof msg === 'object' ? msg.status || null : null,
    error: (msg && typeof msg === 'object' ? msg.error : null) || metadata.error || null,
    reply: msg
});
