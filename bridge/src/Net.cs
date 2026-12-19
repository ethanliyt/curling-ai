using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace CurlingBridge
{
    /// <summary>
    /// Localhost TCP server speaking newline-delimited JSON. One engine client at a time.
    /// Incoming lines are queued for the Unity main thread; sends happen on the main thread.
    /// </summary>
    internal sealed class Net : IDisposable
    {
        private readonly int _port;
        private TcpListener _listener;
        private Thread _thread;
        private volatile bool _running;
        private readonly object _writeLock = new object();
        private TcpClient _client;
        private StreamWriter _writer;

        public readonly ConcurrentQueue<string> Inbox = new ConcurrentQueue<string>();
        public volatile bool Connected;

        public Net(int port) { _port = port; }

        public void Start()
        {
            _running = true;
            _listener = new TcpListener(IPAddress.Loopback, _port);
            _listener.Start();
            _thread = new Thread(AcceptLoop) { IsBackground = true, Name = "CurlingBridgeNet" };
            _thread.Start();
        }

        private void AcceptLoop()
        {
            while (_running)
            {
                TcpClient client;
                try { client = _listener.AcceptTcpClient(); }
                catch
                {
                    if (!_running) return;
                    Thread.Sleep(200);
                    continue;
                }
                client.NoDelay = true;
                var stream = client.GetStream();
                lock (_writeLock)
                {
                    _client = client;
                    _writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                }
                Connected = true;
                Inbox.Enqueue("{\"cmd\":\"__connected\"}");
                try
                {
                    var reader = new StreamReader(stream, new UTF8Encoding(false));
                    string line;
                    while (_running && (line = reader.ReadLine()) != null)
                    {
                        if (line.Length > 0) Inbox.Enqueue(line);
                    }
                }
                catch { /* client went away */ }
                Connected = false;
                lock (_writeLock)
                {
                    try { _client?.Close(); } catch { }
                    _client = null;
                    _writer = null;
                }
                Inbox.Enqueue("{\"cmd\":\"__disconnected\"}");
            }
        }

        public void Send(string line)
        {
            lock (_writeLock)
            {
                if (_writer == null) return;
                try { _writer.WriteLine(line); }
                catch { Connected = false; }
            }
        }

        public void Dispose()
        {
            _running = false;
            try { _listener?.Stop(); } catch { }
            lock (_writeLock) { try { _client?.Close(); } catch { } }
        }
    }
}
