// Depth and registered worker groups own their cancellation. Imports, pose
// recovery and collector jobs drain without being signalled by this path.
export function createServerLifecycle({server,depthControllers,depthTasks,managedJobs=[],otherTasks=new Set(),timeoutMs=6000,onStopping=()=>{},exit=code=>process.exit(code),log=console.error}) {
  let stopping=false,pending=null;
  function track(task) {
    otherTasks.add(task);
    const remove=()=>otherTasks.delete(task);
    task.then(remove,remove);
    return task;
  }
  function shutdown(signal='SIGTERM') {
    if(pending)return pending;
    stopping=true;
    onStopping();
    pending=(async()=>{
      // Stop accepting requests but let active import/upload HTTP streams drain.
      const closed=new Promise(resolve=>server.close(resolve));
      server.closeIdleConnections?.();
      const groups=[{label:'Depth',controllers:depthControllers,tasks:depthTasks,timeoutMs},...managedJobs];
      const cleanup=groups.map(group=>{
        const tasks=[...group.tasks.values()];
        for(const controller of group.controllers.values())if(!controller.signal.aborted)controller.abort(Error(`Server shutting down (${signal})`));
        return (async()=>{
          let timer;
          const okay=await Promise.race([Promise.allSettled(tasks).then(()=>true),new Promise(resolve=>{timer=setTimeout(()=>resolve(false),group.timeoutMs??timeoutMs)})]);
          clearTimeout(timer);
          if(!okay)log(`${group.label} cleanup exceeded its shutdown deadline; commands must enforce owned process termination.`);
          return okay;
        })();
      });
      const allStopped=(await Promise.all(cleanup)).every(Boolean);
      if(otherTasks.size)log('Waiting for existing capture imports/collectors/recovery to finish before exit.');
      while(otherTasks.size)await Promise.allSettled([...otherTasks]);
      await closed;
      exit(allStopped?0:1);
    })();
    return pending;
  }
  function install(signals=process) {
    const onTerm=()=>{void shutdown('SIGTERM')},onInt=()=>{void shutdown('SIGINT')};
    signals.on('SIGTERM',onTerm);signals.on('SIGINT',onInt);
    return ()=>{signals.off('SIGTERM',onTerm);signals.off('SIGINT',onInt)};
  }
  return {track,shutdown,install,get stopping(){return stopping}};
}
