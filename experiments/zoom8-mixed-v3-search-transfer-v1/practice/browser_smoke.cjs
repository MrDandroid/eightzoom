const {spawn}=require("node:child_process");
const {once}=require("node:events");
const fs=require("node:fs"), os=require("node:os"), path=require("node:path"), readline=require("node:readline");
const [playwrightPath, chromePath, mode, evidencePath]=process.argv.slice(2);
const {chromium}=require(playwrightPath);
async function main(){
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"eightzoom-practice-smoke-"));
  if(mode!=="B") throw Error("only the approved river desktop is released");
  const server=spawn(process.env.PYTHON || "python", [path.join(__dirname,"serve.py"),
    "--port","0","--store",path.join(dir,"isolated.sqlite"),"--no-browser"],{windowsHide:true});
  const lines=readline.createInterface({input:server.stdout});
  let browser;
  try{
    const [url]=await once(lines,"line");
    browser=await chromium.launch({executablePath:chromePath,headless:true,args:["--no-first-run"]});
    const page=await browser.newPage({viewport:{width:1440,height:960}}), errors=[];
    page.on("pageerror",e=>errors.push(String(e)));
    await page.goto(url);
    await page.getByRole("region",{name:"八人扑克桌"}).waitFor();
    await page.getByRole("button",{name:"暂停电脑行动"}).click();
    if(await page.locator("[data-seat]").count()!==8) throw Error("not an eight-seat native table");
    const switchUnit=page.getByRole("button",{name:"筹码",exact:true});
    await switchUnit.click();
    if(await switchUnit.getAttribute("aria-pressed")!=="true") throw Error("unit switch");
    await page.getByRole("button",{name:"快速弃牌换桌"}).click();
    await page.getByRole("button",{name:/第 1 手/}).click();
    await page.getByRole("dialog").waitFor();
    if(!(await page.getByRole("dialog").innerText()).includes("基础策略")) throw Error("source log absent");
    await page.getByRole("button",{name:"关闭",exact:true}).click();
    await page.getByRole("button",{name:"继续电脑行动"}).click();
    await page.waitForFunction(()=>document.querySelectorAll(".v3-action").length>0,null,{timeout:30000});
    await page.locator(".v3-action").first().click();
    await page.waitForFunction(()=>/已弃牌|本手|过牌/.test(document.querySelector(".hero-seat").innerText));
    if(errors.length) throw Error(errors.join("\n"));
    const out=path.resolve(evidencePath);
    await page.screenshot({path:path.join(path.dirname(out),"desk-"+mode+".png"),fullPage:true});
    fs.writeFileSync(out,JSON.stringify({mode,browser:browser.version(),seats:8,unitSwitch:true,
      pause:true,quickFold:true,reviewBotSources:true,humanAct:true,pageErrors:errors},null,2));
  }finally{
    if(browser)await browser.close(); lines.close();
    server.kill(); await new Promise(resolve=>server.exitCode===null?server.once("exit",resolve):resolve());
    // The server closes its pipe to the model process when terminated; Windows releases SQLite handles on exit.
    for(const name of fs.readdirSync(dir)) fs.unlinkSync(path.join(dir,name));
    fs.rmdirSync(dir);
  }
}
main().catch(e=>{console.error(e);process.exitCode=1});
