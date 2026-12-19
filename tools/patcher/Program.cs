// Patches the *copy* of Chess On Ice's SSWScriptAssembly.dll so it loads CurlingBridge.
//
// Usage: dotnet Patcher.dll <Managed dir of the app copy> <path to CurlingBridge.dll>
//
// Injects two static calls (no runtime detours, so it works on arm64 Mono):
//   end of GameController.Start()          -> CurlingBridge.Hooks.OnGameControllerStart(this)
//   end of GameController.PlaceRockInHack() -> CurlingBridge.Hooks.OnRockInHack(this)
// Refuses to touch anything but the exact DLL it was written for.

using System.Security.Cryptography;
using Mono.Cecil;
using Mono.Cecil.Cil;

const string ExpectedSha256 = "fdd1e48bf831be1d7e1571f67570724603995a2cb2981090fc53b78bbc0edf39";

if (args.Length != 2)
{
    Console.Error.WriteLine("usage: Patcher <Managed dir of the app copy> <CurlingBridge.dll>");
    return 1;
}

string managed = Path.GetFullPath(args[0]);
string bridgePath = Path.GetFullPath(args[1]);
string target = Path.Combine(managed, "SSWScriptAssembly.dll");

string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(target))).ToLowerInvariant();
if (sha != ExpectedSha256)
{
    Console.Error.WriteLine($"Refusing to patch: SSWScriptAssembly.dll hash is {sha}, expected {ExpectedSha256}.");
    Console.Error.WriteLine("Rebuild the app copy from the untouched original (tools/build_app.sh).");
    return 2;
}

var resolver = new DefaultAssemblyResolver();
resolver.AddSearchDirectory(managed);
resolver.AddSearchDirectory(Path.GetDirectoryName(bridgePath)!);

var module = ModuleDefinition.ReadModule(target, new ReaderParameters { AssemblyResolver = resolver, InMemory = true });
var bridge = ModuleDefinition.ReadModule(bridgePath, new ReaderParameters { AssemblyResolver = resolver });
var hooks = bridge.GetType("CurlingBridge.Hooks") ?? throw new Exception("CurlingBridge.Hooks not found");

MethodReference Hook(string name) =>
    module.ImportReference(hooks.Methods.Single(m => m.Name == name && m.Parameters.Count == 1));

var gc = module.GetType("GameController") ?? throw new Exception("GameController not found");
InjectBeforeEveryReturn(gc.Methods.Single(m => m.Name == "Start" && !m.HasParameters), Hook("OnGameControllerStart"));
InjectBeforeEveryReturn(gc.Methods.Single(m => m.Name == "PlaceRockInHack" && !m.HasParameters), Hook("OnRockInHack"));

module.Write(target);
File.Copy(bridgePath, Path.Combine(managed, "CurlingBridge.dll"), overwrite: true);
Console.WriteLine($"Patched {target}");
return 0;

static void InjectBeforeEveryReturn(MethodDefinition method, MethodReference hook)
{
    var body = method.Body;
    var il = body.GetILProcessor();
    foreach (var ret in body.Instructions.Where(i => i.OpCode == OpCodes.Ret).ToList())
    {
        var load = il.Create(OpCodes.Ldarg_0);
        var call = il.Create(OpCodes.Call, hook);
        il.InsertBefore(ret, load);
        il.InsertBefore(ret, call);
        // Branches that jumped straight to `ret` must now run the hook first.
        foreach (var ins in body.Instructions)
        {
            if (ins == load || ins == call) continue;
            if (ins.Operand == ret) ins.Operand = load;
            else if (ins.Operand is Instruction[] targets)
                for (int k = 0; k < targets.Length; k++)
                    if (targets[k] == ret) targets[k] = load;
        }
    }
}
