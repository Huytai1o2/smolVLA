// ThingsBoard Script transformation body. Connect only after Filter -> Router Success.
var input = Object.prototype.hasOwnProperty.call(msg, 'values') ? msg.values : msg;
var outgoing = {};
for (var key in metadata) {
    if (Object.prototype.hasOwnProperty.call(metadata, key)) {
        outgoing[key] = metadata[key];
    }
}
if (typeof input.inference_id === 'string' && input.inference_id.length > 0) {
    outgoing.inference_id = input.inference_id;
}
outgoing.ai_action_vector = JSON.stringify([input.zone1, input.zone2, input.zone3]);
outgoing.oneway = 'false';
outgoing.persistent = 'false';
outgoing.retries = '0';
return {
    msg: {method: 'setActionVector', params: {action_vector: [input.zone1, input.zone2, input.zone3]}},
    metadata: outgoing,
    msgType: 'RPC_CALL_FROM_SERVER_TO_DEVICE'
};
