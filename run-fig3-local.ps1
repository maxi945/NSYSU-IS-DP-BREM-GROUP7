param([int]$Rounds = 1000)
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $py -c "import torch, torchvision, opacus; print(torch.__version__, torchvision.__version__, opacus.__version__, torch.cuda.is_available())"
if ($LASTEXITCODE) { throw 'PyTorch dependencies are unavailable.' }
$cases = @(
    @{ Name='dpbrem'; Privacy='cdp'; Clip='center_clip'; Beta=0.9; K=30 },
    @{ Name='dplfh'; Privacy='ldp'; Clip='center_clip'; Beta=0.9; K=0 },
    @{ Name='dplfh'; Privacy='ldp'; Clip='center_clip'; Beta=0.9; K=30 },
    @{ Name='dpbrem'; Privacy='cdp'; Clip='center_clip'; Beta=0.9; K=20 },
    @{ Name='dplfh'; Privacy='ldp'; Clip='center_clip'; Beta=0.9; K=20 },
    @{ Name='dpfedsgd'; Privacy='cdp'; Clip='direct_clip'; Beta=0; K=0 },
    @{ Name='dpfedsgd'; Privacy='cdp'; Clip='direct_clip'; Beta=0; K=20 },
    @{ Name='dpfedsgd'; Privacy='cdp'; Clip='direct_clip'; Beta=0; K=30 }
)
$folder = if ($Rounds -eq 1000) { 'fig3' } else { 'smoke' }
New-Item -ItemType Directory -Force logs, "results/$folder" | Out-Null
foreach ($case in $cases) {
    $attack = if ($case.K) { 'ipm' } else { 'no_attack' }
    $name = '{0}_{1}_K{2}_sigma006_T{3}_seed1' -f $case.Name,$attack,$case.K,$Rounds
    $out = "results/$folder/$name.p"
    $log = "logs/$name.log"
    if (Test-Path -LiteralPath $out) { continue }
    Write-Host "$(Get-Date -Format s) Starting $name"
    $runArgs = @('-u','main.py','-D','mnist','-n','100','-p','0.05','-q','1','-lr','0.1','-lrdecay','0.1',
        '--aggregate-method','average','--privacy-type',$case.Privacy,'-sigma','0.06','-R','10',
        '--client-clip-type',$case.Clip,'-C','1','-beta',[string]$case.Beta,'--attack-type',$attack,
        '-K',[string]$case.K,'-T',[string]$Rounds,'--seed','1','--show-iter-acc','--filename',$out)
    # Keep a complete log while also showing the live tqdm progress in the
    # user's terminal. This makes long runs visibly monitorable.
    & $py @runArgs 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath $out)) {
        Get-Content -LiteralPath $log -Tail 20
        throw "Run failed: $name"
    }
    Get-Content -LiteralPath $log -Tail 4
    if ($Rounds -ne 1000) { break }
    python summarize-fig3.py
}

