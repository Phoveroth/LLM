#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <windows.h>
#include <filesystem>
#include <mutex>

#define mergesSize 20222 //20222
#define CPUS 16

struct bpe_merge
{
    int first;
    int second;
    int to;
};

class encoder
{
public:
    encoder(int ID, std::mutex* mtx);
    ~encoder();
    
    void encode(std::string* FileName);
    
    int Begin;
    int End;
    
    std::string Path = "C:/Users/ardad/Desktop/VSAI/wikipedia_texts/real_texts";
private:

    void load();
    void test();

    bpe_merge merges[mergesSize];

    int ID;
    int size;
    int file_count = 0;
    const int SIZE = 512000;

    int* idx = new int[SIZE];
    int* result = new int[SIZE];
};