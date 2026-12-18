import { display } from '/i18n.js';

export function setupVoice(button, caption) {
  let active;
  function stop(message = 'Voice input off') {
    const session = active;
    active = null;
    if (session) {
      session.socket?.close();
      session.stream?.getTracks().forEach(track => track.stop());
      session.ctx?.close();
    }
    display(button, 'Start voice');
    if (message) display(caption, message);
  }
  button.disabled = false;
  button.onclick = async () => {
    if (active) { stop('Voice input off'); return; }
    const session = active = {};
    display(button, 'Stop voice');
    display(caption, 'Opening microphone…');
    try {
      const ctx = session.ctx = new AudioContext({sampleRate:24000});
      if (ctx.sampleRate !== 24000) throw new Error('This browser needs 24 kHz audio support.');
      await ctx.resume();
      await ctx.audioWorklet.addModule('/pcm.js');
      if (active !== session) return;
      const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}});
      if (active !== session) { stream.getTracks().forEach(track => track.stop()); return; }
      session.stream = stream;
      const pcm = new AudioWorkletNode(ctx, 'pcm');
      const socket = session.socket = new WebSocket(`ws://${location.host}/voice`);
      display(caption, 'Connecting to Realtime…');
      stream.getAudioTracks()[0].onended = () => { if (active === session) stop('Microphone disconnected'); };
      socket.onmessage = event => {
        if (active !== session) return;
        const data = JSON.parse(event.data);
        display(caption, data.text, data.transcript === true);
        if (data.error) session.error = data.text;
        if (data.ready) {
          ctx.createMediaStreamSource(stream).connect(pcm);
          pcm.connect(ctx.destination);
        }
      };
      socket.onclose = () => { if (active === session) stop(session.error || 'Voice disconnected. Restart voice input.'); };
      socket.onerror = () => { session.error = 'Voice connection failed. Check the service and other tabs.'; };
      pcm.port.onmessage = event => {
        if (active !== session || socket.readyState !== WebSocket.OPEN) return;
        if (socket.bufferedAmount > 48000) { stop('Voice input stopped because audio was backing up.'); return; }
        socket.send(event.data);
      };
    } catch (error) {
      if (active === session) stop(`Could not start voice input: ${error.message}`);
    }
  };
  return stop;
}
