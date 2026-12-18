// ThingsBoard Script Filter. Select JavaScript and paste this function body.
if (msgType !== 'POST_TELEMETRY_REQUEST' || !metadata || metadata.deviceName !== 'AI_SERVER_DATN26') {
    return false;
}
if (!msg || typeof msg !== 'object' || Array.isArray(msg)) {
    return false;
}
var input = Object.prototype.hasOwnProperty.call(msg, 'values') ? msg.values : msg;
if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return false;
}
var zones = [input.zone1, input.zone2, input.zone3];
function validLevel(value) {
    return typeof value === 'number' && value >= 0 && value <= 3 && Math.floor(value) === value;
}
if (!zones.every(validLevel)) {
    return false;
}
if (!Object.prototype.hasOwnProperty.call(input, 'action_vector')) {
    return true;
}
var vector = input.action_vector;
return Array.isArray(vector) && vector.length === 3 &&
    vector[0] === zones[0] && vector[1] === zones[1] && vector[2] === zones[2];
