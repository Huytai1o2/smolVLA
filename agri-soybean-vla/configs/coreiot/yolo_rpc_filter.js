// ThingsBoard Script Filter body for the direct RPC branch of Yolo_Uno.
if (msgType !== 'RPC_CALL_FROM_SERVER_TO_DEVICE' || !msg ||
    msg.method !== 'setActionVector' || !msg.params || !Array.isArray(msg.params.action_vector)) {
    return false;
}
var vector = msg.params.action_vector;
return vector.length === 3 && vector.every(function (level) {
    return typeof level === 'number' && level >= 0 && level <= 3 && Math.floor(level) === level;
});
