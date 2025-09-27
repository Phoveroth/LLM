#include "encoding.h"

// [77, 101, 114, 104, 97, 98, 97, 32, 98, 101, 110, 105, 109, 32, 97, 100, 196, 177, 109, 32, 97, 114, 100, 97, 33]
// [77, 261, 104, 10992, 16455, 20460, 17741, 33]

// C:/Users/ardad/Desktop/VSAI/wikipedia_texts/real_texts

encoder::encoder(int ID, std::mutex* mtx): ID(ID)
{
    load();

    {
        std::lock_guard<std::mutex> lock(*mtx);
        std::cout << ID << " is ready" << std::endl;
    }

    int length = (file_count / CPUS);
    
    if (ID == 15)
    {
        Begin = ID * length;
        End = file_count;
    } else
    {
        Begin = ID * length;
        End = (ID+1) * length;
    }

    int index = 0;
    
    for (const auto & entry : std::filesystem::directory_iterator(Path))
    {
        if (index < Begin)
        {
            index++;
            continue;
        }
        
        std::string CurrentFile = entry.path().string();
        encode(&CurrentFile);

        if (((index - Begin) % 100 == 0) && (ID == 0))
        {
            std::cout << index << " / " << length << std::endl;
        }

        index++;

        if (index == End)
        {
            break;
        }
    }
}

encoder::~encoder()
{
    delete[] idx;
    delete[] result;

}

void encoder::encode(std::string* FilePath)
{
    std::ifstream File;

    File.open(*FilePath, std::ios::binary);

    if (File.fail())
    {
        std::cout << "ID: " << ID << " Couldn't open the " << *FilePath << "\n";
        return;
    }

    int idxi = 0;

    char temp;

    while (File.get(temp))
    {
        if ((int)(static_cast<unsigned char>(temp)) != 13)
        {
            idx[idxi] = static_cast<unsigned char>(temp);
            idxi++;
        }
    }
    
    File.close();

    int idxr = 0;
    
    for (bpe_merge merge : merges)
    {
        int idx_length = idxi;
        idxr = 0;

        for (int i = 0; i < idx_length; i++)
        {
            if (i == idx_length - 1)
            {
                result[idxr] = idx[i];
                idxr++;
                break;
            }
            
            if (merge.first == idx[i] && merge.second == idx[i+1])
            {
                result[idxr] = merge.to;
                idxr++;
                i++;
            } else
            {
                result[idxr] = idx[i];
                idxr++;
            }
        }

        for (int i = 0; i < idxr; i++)
        {
            idx[i] = result[i];
        }

        idxi = idxr;
    }

    size = idxi;

    std::ofstream file("encoded/" + FilePath->substr(55));

    for (int i = 0; i < size; i++)
    {
        file << idx[i] << " ";
    }
    
    file.close();
}

void encoder::load()
{
    std::ifstream f("mergesdata.txt");
    int number;

    for (int i = 0; i < mergesSize; i++)
    {
        f >> number;
        merges[i].first = number;
        f >> number;
        merges[i].second = number;
        f >> number;
        merges[i].to = number;
    }
    f.close();

    for (const auto & entry : std::filesystem::directory_iterator(Path))
    {
        file_count++;
    }
}

void encoder::test()
{
    std::ifstream File;

    File.open("bleh", std::ios::binary);

    if (File.fail())
    {
        std::cout << "ID: " << ID << " Couldn't open the " << "bleh" << "\n";
        return;
    }
    
    int* idx = new int[SIZE];
    int idxi = 0;

    char temp;

    while (File.get(temp))
    {
        idx[idxi] = static_cast<unsigned char>(temp);
        idxi++;
    }
    
    File.close();

    for (int i = 0; i < idxi; i++)
    {
        std::cout << idx[i] << " ";
    } std::cout << "\n";
    
}
