#include "encoding.h"

std::mutex cout_mutex;

void run_on_core(int id) {
    auto mask = (static_cast<DWORD_PTR>(1) << id);
    SetThreadAffinityMask(GetCurrentThread(), mask);

    encoder Enc(id, &cout_mutex);
}

int main()
{
    std::cout << "Start\n";
    
    std::vector<std::thread> threads;

    for (int i = 0; i < CPUS; i++) {
        threads.emplace_back(run_on_core, i);
    }

    for (auto& t : threads) {
        t.join();
    }

    std::cout << "Finish\n";

    return 0;
}