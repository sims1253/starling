import { contextBridge, ipcRenderer } from 'electron'
import type { Bridge, Snapshot } from './protocol.ts'
const bridge: Bridge = {
  snapshot: () => ipcRenderer.invoke('desktop:snapshot'),
  send: (intent) => ipcRenderer.invoke('desktop:send', intent),
  subscribe(listener) {
    const receive = (_: unknown, snapshot: Snapshot | null) => listener(snapshot)
    ipcRenderer.on('desktop:projection', receive)
    return () => {
      ipcRenderer.off('desktop:projection', receive)
    }
  },
}
contextBridge.exposeInMainWorld('starling', bridge)
