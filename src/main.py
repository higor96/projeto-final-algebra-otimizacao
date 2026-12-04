import bonus
import questao1
import questao2
import questao3
import questao4
import questao5
import questao6


def main():
    for module in (questao1, questao2, questao3, questao4, questao5, questao6, bonus):
        module.main()
        print()
    print("Todas as validações numéricas passaram.")


if __name__ == "__main__":
    main()
