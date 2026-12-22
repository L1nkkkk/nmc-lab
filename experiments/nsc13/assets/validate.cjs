const path=require("path"), fs=require("fs"), val=require("gltf-validator");
(async function(){
 const root=path.resolve(process.argv[2]||path.join(__dirname,"../../../data/nsc13"));
 let result={};
 for(const n of process.argv.slice(3)){
  let file=path.join(root,"ready",n+".glb");
  if(!fs.existsSync(file))file=path.join(root,n+".glb");
  if(!fs.existsSync(file))file=path.join(root,n,n+"_4k.gltf");
  const uri=path.basename(file);
  const v=await val.validateBytes(fs.readFileSync(file),{uri,maxIssues:50000,ignoredIssues:["ACCESSOR_JOINTS_USED_ZERO_WEIGHT"],externalResourceFunction:r=>Promise.resolve(fs.readFileSync(path.join(path.dirname(file),r)))});
  const {numErrors,numWarnings,numInfos,numHints,truncated,messages}=v.issues;
  const counts={};
  for (let m of messages) {let k=m.severity+"_"+m.code;counts[k]=(counts[k]||0)+1;}
  result[n]={numErrors,numWarnings,numInfos,numHints,truncated,counts,firstErrors:messages.filter(m=>m.severity===0).slice(0,3)};
  console.log(n,numErrors,numWarnings,JSON.stringify(counts).slice(0,220));
  fs.writeFileSync(path.join(root,'validation.json'),JSON.stringify(result,null,2));
 }
})().catch(e=>{console.error(e);process.exitCode=1});
