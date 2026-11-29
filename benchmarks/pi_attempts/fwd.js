// Runs inside a --network=none attempt container with the mounted node: maps loopback ports onto the gateway's
// Unix sockets in /run/att (127.0.0.1:8000 = the model server, 127.0.0.1:3128 = the registry-only HTTP proxy).
const net = require('net');
for (const [port, sock] of [[8000, '/run/att/model.sock'], [3128, '/run/att/proxy.sock']]) {
  net.createServer((c) => {
    const u = net.connect(sock);
    c.pipe(u); u.pipe(c);
    c.on('error', () => u.destroy()); u.on('error', () => c.destroy());
    c.on('close', () => u.destroy()); u.on('close', () => c.destroy());
  }).listen(port, '127.0.0.1');
}
