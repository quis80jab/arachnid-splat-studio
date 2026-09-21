const labels={'retry':'Retry connection','open-drive':'Open Google Drive','open-folder':'Open Drive folder','folder-access':'Folder access settings'};

export function renderSourceProblem(container,error,{retry,chooseFiles,fetchImpl=globalThis.fetch}={}) {
 const diagnostic=error?.diagnostic;
 container.replaceChildren();
 if(diagnostic?.provider!=='gdrive')return false;
 const doc=container.ownerDocument,card=doc.createElement('section');
 card.className='source-problem';card.setAttribute('role','alert');
 const title=doc.createElement('strong');title.textContent=diagnostic.title;
 const detail=doc.createElement('p');detail.textContent=diagnostic.detail;
 const folder=doc.createElement('small');folder.textContent=diagnostic.root||'';
 const actions=doc.createElement('div');actions.className='source-problem-actions';
 const status=doc.createElement('small');status.setAttribute('role','status');
 // The browser's user-selected File objects use the existing upload path.
 // This does not grant the server access or relabel a denied mount as ready.
 if(typeof chooseFiles==='function') {
  const pick=doc.createElement('button');pick.type='button';pick.className='small-btn';pick.textContent='Choose capture files…';
  pick.onclick=()=>{
   status.textContent='Choose captures from Google Drive in the file dialog. Folder browsing stays blocked until macOS access is restored.';
   // Invoke synchronously inside the gesture: browsers require this for pickers.
   try {chooseFiles()}catch(error){status.textContent=error.message}
  };
  actions.append(pick);
 }
 for(const action of diagnostic.actions||['retry']) {
  if(!Object.hasOwn(labels,action))continue;
  const button=doc.createElement('button');button.type='button';button.className='small-btn';button.textContent=labels[action];
  button.onclick=async()=>{
   button.disabled=true;status.textContent='';
   try {
    if(action==='retry'){await retry();return}
    const response=await fetchImpl('/api/source-recovery/gdrive',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action})});
    const result=await response.json();if(!response.ok)throw Error(result.error||'Could not open recovery settings');
    status.textContent='Opened. After checking access, choose Retry connection.';
   } catch(error) {status.textContent=error.message}
   finally {button.disabled=false}
  };
  actions.append(button);
 }
 card.append(title,detail,folder,actions,status);container.append(card);return true;
}
