/***
*
*   Copyright (c) 1996-2002, Valve LLC. All rights reserved.
*
*   This product contains software technology licensed from Id
*   Software, Inc. ("Id Technology"). Id Technology (c) 1996 Id Software, Inc.
*   All Rights Reserved.
*
****/

// RadBruter's 64-bit scheduler runs independent transfer work in parallel.
// Other legacy phases and the reference bake retain their serial execution.
#include "cmdlib.h"
#define NO_THREAD_NAMES
#include "threads.h"
#include "runtime.h"

int numthreads = -1;

void ThreadSetDefault(void)
{
    numthreads = lm_thread_count(numthreads);
    qprintf("%i threads\n", numthreads);
}

void ThreadLock(void) { lm_thread_lock(); }
void ThreadUnlock(void) { lm_thread_unlock(); }
int GetThreadWork(void) { return lm_thread_work(); }

void RunThreadsOn(int count, qboolean show, void (*func)(int))
{
    lm_run_threads(count, show, 0, func);
}

void RunThreadsOnIndividual(int count, qboolean show, void (*func)(int))
{
    lm_run_threads(count, show, 1, func);
}
