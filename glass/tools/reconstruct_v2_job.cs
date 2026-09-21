// Windows-only process boundary. Loaded by reconstruct_v2_remote.ps1.
// Windows atomically creates the suspended trainer inside its non-breakaway job.
// https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects
using System;
using System.ComponentModel;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;

public sealed class ReconstructionJob : IDisposable {
    public sealed class ProcessIdentity {
        public int Pid { get; set; }
        public string ImagePath { get; set; }
        // Exact unsigned 100 ns ticks from GetProcessTimes; serialized as a string.
        public string CreationTimeFileTime { get; set; }
        public string StartTimeUtcTicks { get; set; }
        public string StartTimeUtc { get; set; }
        public bool Running { get; set; }
    }
    [StructLayout(LayoutKind.Sequential)] struct Limits {
        public long ProcessTime, JobTime; public uint Flags;
        public UIntPtr Min, Max; public uint Active; public UIntPtr Affinity;
        public uint Priority, Scheduling;
    }
    [StructLayout(LayoutKind.Sequential)] struct Io { public ulong a,b,c,d,e,f; }
    [StructLayout(LayoutKind.Sequential)] struct Extended {
        public Limits Basic; public Io IO; public UIntPtr ProcessMemory, JobMemory, PeakProcess, PeakJob;
    }
    [StructLayout(LayoutKind.Sequential)] struct Accounting {
        public long User, Kernel, PeriodUser, PeriodKernel;
        public uint Faults, TotalProcesses, ActiveProcesses, TerminatedProcesses;
    }
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] struct Startup {
        public uint Size; public string Reserved, Desktop, Title;
        public uint X,Y,XSize,YSize,XCount,YCount,Fill,Flags;
        public ushort Show, ReservedSize; public IntPtr ReservedPointer, Input, Output, Error;
    }
    [StructLayout(LayoutKind.Sequential)] struct ProcessInfo { public IntPtr Process, Thread; public uint Id, ThreadId; }
    [StructLayout(LayoutKind.Sequential)] struct StartupEx { public Startup Startup; public IntPtr Attributes; }
    [StructLayout(LayoutKind.Sequential)] struct Security { public int Length; public IntPtr Descriptor; public int Inherit; }
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr a, string name);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr OpenJobObject(uint access, bool inherit, string name);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetInformationJobObject(IntPtr j, int c, ref Extended v, int n);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool QueryInformationJobObject(IntPtr j, int c, out Accounting v, int n, IntPtr r);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool InitializeProcThreadAttributeList(IntPtr a, int count, uint flags, ref IntPtr size);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool UpdateProcThreadAttribute(IntPtr a, uint flags, IntPtr attribute, IntPtr value, IntPtr size, IntPtr previous, IntPtr result);
    [DllImport("kernel32.dll")] static extern void DeleteProcThreadAttributeList(IntPtr a);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateJobObject(IntPtr j, uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateProcess(IntPtr p, uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint ResumeThread(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetProcessTimes(IntPtr p, out long creation, out long exit, out long kernel, out long user);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern bool QueryFullProcessImageName(IntPtr p, uint flags, StringBuilder path, ref uint size);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern bool CreateProcess(
        string app, StringBuilder cmd, IntPtr pa, IntPtr ta, bool inherit, uint flags,
        IntPtr env, string cwd, ref StartupEx si, out ProcessInfo pi);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr CreateFile(
        string path, uint access, uint share, ref Security sa, uint disposition, uint flags, IntPtr template);

    IntPtr job = IntPtr.Zero, log = IntPtr.Zero; ProcessInfo process;
    public int Pid { get { return (int)process.Id; } }
    public string RequestedCommandLine { get; private set; }
    public ProcessIdentity Identity { get { return ReadIdentity(process.Process, Pid); } }
    static void Check(bool ok) { if (!ok) throw new Win32Exception(Marshal.GetLastWin32Error()); }
    public ReconstructionJob(string name, string exe, string command, string cwd, string logPath) {
        RequestedCommandLine=command;
        try {
            job = CreateJobObject(IntPtr.Zero, name);
            if (job == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
            if (Marshal.GetLastWin32Error() == 183) throw new InvalidOperationException("Owned job already exists");
            Extended limits = new Extended(); limits.Basic.Flags = 0x2000; // KILL_ON_JOB_CLOSE, no breakaway
            Check(SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf(typeof(Extended))));
            Security sa = new Security(); sa.Length=Marshal.SizeOf(typeof(Security)); sa.Inherit=1;
            log=CreateFile(logPath,0x40000000,3,ref sa,1,0x80,IntPtr.Zero); // CREATE_NEW
            if (log == new IntPtr(-1)) { log=IntPtr.Zero; throw new Win32Exception(Marshal.GetLastWin32Error()); }
            StartupEx si = new StartupEx(); si.Startup.Size=(uint)Marshal.SizeOf(typeof(StartupEx));
            si.Startup.Flags=0x100; si.Startup.Output=log; si.Startup.Error=log;
            IntPtr bytes=IntPtr.Zero, jobList=IntPtr.Zero; bool initialized=false;
            InitializeProcThreadAttributeList(IntPtr.Zero,1,0,ref bytes);
            si.Attributes=Marshal.AllocHGlobal(bytes);
            try {
                Check(InitializeProcThreadAttributeList(si.Attributes,1,0,ref bytes)); initialized=true;
                jobList=Marshal.AllocHGlobal(IntPtr.Size); Marshal.WriteIntPtr(jobList,job);
                // PROC_THREAD_ATTRIBUTE_JOB_LIST (Windows 10+): no suspended-orphan race.
                Check(UpdateProcThreadAttribute(si.Attributes,0,new IntPtr(0x2000D),jobList,
                                                new IntPtr(IntPtr.Size),IntPtr.Zero,IntPtr.Zero));
                Check(CreateProcess(exe,new StringBuilder(command),IntPtr.Zero,IntPtr.Zero,true,
                                    0x08080004,IntPtr.Zero,cwd,ref si,out process)); // NO_WINDOW | EXTENDED_STARTUPINFO | SUSPENDED
            } finally {
                if(initialized) DeleteProcThreadAttributeList(si.Attributes);
                Marshal.FreeHGlobal(si.Attributes);
                if(jobList!=IntPtr.Zero) Marshal.FreeHGlobal(jobList);
            }
        } catch {
            // The handle is from this exact CreateProcess, still suspended, never a PID lookup.
            if(process.Process != IntPtr.Zero) TerminateProcess(process.Process,125);
            Dispose(); throw;
        }
    }
    public void Resume() { if(ResumeThread(process.Thread)==UInt32.MaxValue) throw new Win32Exception(Marshal.GetLastWin32Error()); }
    public bool Exited { get { return WaitForSingleObject(process.Process,0)==0; } }
    public uint ExitCode { get { uint c; Check(GetExitCodeProcess(process.Process,out c)); return c; } }
    public void Kill(uint code) { Check(TerminateJobObject(job,code)); }
    public uint Active { get { return Count(job); } }
    static ProcessIdentity ReadIdentity(IntPtr handle, int pid) {
        long creation, exit, kernel, user;
        Check(GetProcessTimes(handle,out creation,out exit,out kernel,out user));
        StringBuilder image=new StringBuilder(32768); uint chars=(uint)image.Capacity;
        Check(QueryFullProcessImageName(handle,0,image,ref chars));
        uint wait=WaitForSingleObject(handle,0);
        if(wait!=0 && wait!=258) throw new Win32Exception(Marshal.GetLastWin32Error());
        DateTime start=DateTime.FromFileTimeUtc(creation);
        return new ProcessIdentity { Pid=pid, ImagePath=image.ToString(),
            CreationTimeFileTime=creation.ToString(CultureInfo.InvariantCulture),
            StartTimeUtcTicks=start.Ticks.ToString(CultureInfo.InvariantCulture),
            StartTimeUtc=start.ToString("o",CultureInfo.InvariantCulture), Running=wait==258 };
    }
    public static ProcessIdentity ReadProcessIdentity(int pid) {
        if(pid<=0) throw new ArgumentOutOfRangeException("pid");
        // Query + synchronize only. Reconnect never obtains termination rights by PID.
        IntPtr handle=OpenProcess(0x00101000,false,(uint)pid);
        if(handle==IntPtr.Zero) {
            int error=Marshal.GetLastWin32Error();
            if(error==87) return null; // Kernel says this nonzero PID does not exist.
            throw new Win32Exception(error); // Access denied/unknown is not closure.
        }
        try {
            // A terminated process object may remain openable while its image is already gone.
            if(Signaled(handle)) return null;
            try {
                ProcessIdentity identity=ReadIdentity(handle,pid);
                return identity.Running ? identity : null;
            } catch(Win32Exception) {
                // Only the retained kernel handle's exit signal proves this query raced exit.
                // Access denial or an unreadable image on a live process remains an error.
                if(Signaled(handle)) return null;
                throw;
            }
        } finally { CloseHandle(handle); }
    }
    static bool Signaled(IntPtr handle) {
        uint wait=WaitForSingleObject(handle,0);
        if(wait==0) return true;
        if(wait==258) return false;
        throw new Win32Exception(Marshal.GetLastWin32Error());
    }
    static uint Count(IntPtr h) {
        Accounting a; Check(QueryInformationJobObject(h,1,out a,Marshal.SizeOf(typeof(Accounting)),IntPtr.Zero));
        return a.ActiveProcesses;
    }
    public static uint ActiveNamed(string name) {
        IntPtr h=OpenJobObject(4,false,name);
        if(h==IntPtr.Zero) {
            int e=Marshal.GetLastWin32Error(); if(e==2) return 0;
            throw new Win32Exception(e);
        }
        try { return Count(h); } finally { CloseHandle(h); }
    }
    public void Dispose() {
        if(job!=IntPtr.Zero) { CloseHandle(job); job=IntPtr.Zero; }
        if(process.Thread!=IntPtr.Zero) { CloseHandle(process.Thread); process.Thread=IntPtr.Zero; }
        if(process.Process!=IntPtr.Zero) { CloseHandle(process.Process); process.Process=IntPtr.Zero; }
        if(log!=IntPtr.Zero) { CloseHandle(log); log=IntPtr.Zero; }
    }
}
