-- startup script for 3D.lua
-- Golly の My-scripts/3D-start.lua に置いて 3D.lua を開くと動く。環境変数 GOLLY_DIR の jobs.txt の各行「RLE3 出力の名前 世代 画面を撮る世代（なければ -）」を順に実行する
local D=os.getenv("GOLLY_DIR").."/"
local gp = golly()
local log=io.open(D.."run.log","w")
local function dump(p) local h=io.open(p,"w"); for _,c in ipairs(GetCells()) do h:write(c[1]," ",c[2]," ",c[3],"\n") end h:close() end
local function shot(p) Refresh(true); gp.update(); gp.doevent(""); gp.sleep(400); os.execute("import -window root "..p) end
for line in io.lines(D.."jobs.txt") do
  local file,out,n,pics = line:match("(%S+) (%S+) (%d+) (%S+)")
  OpenPattern(file); n=tonumber(n)
  log:write(file," size ",GetGridSize()," rule ",GetRule()," pop0 ",GetPopulation(),"\n")
  local P={} ; for k in pics:gmatch("%d+") do P[tonumber(k)]=true end
  local h=io.open(out..".pop","w"); h:write(GetPopulation(),"\n"); dump(out..".0")
  if P[0] and pics~="-" then shot(out.."_0.png") end
  for t=1,n do Step(1); h:write(GetPopulation(),"\n"); if P[t] then dump(out.."."..t); shot(out.."_"..t..".png") end end
  h:close(); dump(out..".end"); log:flush()
end
log:write("end\n") log:close()
