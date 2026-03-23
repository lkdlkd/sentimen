/**
 * src/state.js
 * Trạng thái crawler (singleton) và hàm broadcast SSE.
 */

const crawlState = {
  running:       false,
  stopRequested: false,
  clients:       [],  // SSE response objects
  lastLog:       [],  // buffer log cho client kết nối muộn
};

/**
 * Gửi message tới tất cả SSE client đang kết nối.
 * @param {string} msg
 * @param {'log'|'info'|'success'|'warn'|'error'|'done'} type
 */
function broadcast(msg, type = "log") {
  const entry = { type, msg, time: new Date().toLocaleTimeString("vi-VN") };
  const data  = JSON.stringify(entry);
  crawlState.clients.forEach((res) => res.write(`data: ${data}\n\n`));
  crawlState.lastLog.push(entry);
  if (crawlState.lastLog.length > 500) crawlState.lastLog.shift();
}

module.exports = { crawlState, broadcast };
