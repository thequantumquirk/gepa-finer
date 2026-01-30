import os
import random

import dspy
from datasets import load_dataset
from dspy import GEPA
from tqdm import tqdm

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

TAG_NAMES = [
    "O",
    "B-AccrualForEnvironmentalLossContingencies", "I-AccrualForEnvironmentalLossContingencies",
    "B-AcquiredFiniteLivedIntangibleAssetsWeightedAverageUsefulLife", "I-AcquiredFiniteLivedIntangibleAssetsWeightedAverageUsefulLife",
    "B-AllocatedShareBasedCompensationExpense", "I-AllocatedShareBasedCompensationExpense",
    "B-AmortizationOfFinancingCosts", "I-AmortizationOfFinancingCosts",
    "B-AmortizationOfIntangibleAssets", "I-AmortizationOfIntangibleAssets",
    "B-AntidilutiveSecuritiesExcludedFromComputationOfEarningsPerShareAmount", "I-AntidilutiveSecuritiesExcludedFromComputationOfEarningsPerShareAmount",
    "B-AreaOfRealEstateProperty", "I-AreaOfRealEstateProperty",
    "B-AssetImpairmentCharges", "I-AssetImpairmentCharges",
    "B-BusinessAcquisitionEquityInterestsIssuedOrIssuableNumberOfSharesIssued", "I-BusinessAcquisitionEquityInterestsIssuedOrIssuableNumberOfSharesIssued",
    "B-BusinessCombinationAcquisitionRelatedCosts", "I-BusinessCombinationAcquisitionRelatedCosts",
    "B-BusinessCombinationConsiderationTransferred1", "I-BusinessCombinationConsiderationTransferred1",
    "B-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedIntangibleAssetsOtherThanGoodwill", "I-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedIntangibleAssetsOtherThanGoodwill",
    "B-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedIntangibles", "I-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedIntangibles",
    "B-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedNet", "I-BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumedNet",
    "B-BusinessCombinationRecognizedIdentifiableAssetsAcquiredGoodwillAndLiabilitiesAssumedNet", "I-BusinessCombinationRecognizedIdentifiableAssetsAcquiredGoodwillAndLiabilitiesAssumedNet",
    "B-CapitalizedContractCostAmortization", "I-CapitalizedContractCostAmortization",
    "B-CashAndCashEquivalentsFairValueDisclosure", "I-CashAndCashEquivalentsFairValueDisclosure",
    "B-CommonStockDividendsPerShareDeclared", "I-CommonStockDividendsPerShareDeclared",
    "B-CommonStockParOrStatedValuePerShare", "I-CommonStockParOrStatedValuePerShare",
    "B-CommonStockSharesAuthorized", "I-CommonStockSharesAuthorized",
    "B-CommonStockSharesOutstanding", "I-CommonStockSharesOutstanding",
    "B-ConcentrationRiskPercentage1", "I-ConcentrationRiskPercentage1",
    "B-ContractWithCustomerLiabilityRevenueRecognized", "I-ContractWithCustomerLiabilityRevenueRecognized",
    "B-CumulativeEffectOfNewAccountingPrincipleInPeriodOfAdoption", "I-CumulativeEffectOfNewAccountingPrincipleInPeriodOfAdoption",
    "B-DebtInstrumentBasisSpreadOnVariableRate1", "I-DebtInstrumentBasisSpreadOnVariableRate1",
    "B-DebtInstrumentCarryingAmount", "I-DebtInstrumentCarryingAmount",
    "B-DebtInstrumentConvertibleConversionPrice1", "I-DebtInstrumentConvertibleConversionPrice1",
    "B-DebtInstrumentFaceAmount", "I-DebtInstrumentFaceAmount",
    "B-DebtInstrumentFairValue", "I-DebtInstrumentFairValue",
    "B-DebtInstrumentInterestRateEffectivePercentage", "I-DebtInstrumentInterestRateEffectivePercentage",
    "B-DebtInstrumentInterestRateStatedPercentage", "I-DebtInstrumentInterestRateStatedPercentage",
    "B-DebtInstrumentMaturityDate", "I-DebtInstrumentMaturityDate",
    "B-DebtInstrumentRedemptionPricePercentage", "I-DebtInstrumentRedemptionPricePercentage",
    "B-DebtInstrumentTerm", "I-DebtInstrumentTerm",
    "B-DebtInstrumentUnamortizedDiscount", "I-DebtInstrumentUnamortizedDiscount",
    "B-DebtWeightedAverageInterestRate", "I-DebtWeightedAverageInterestRate",
    "B-DeferredFinanceCostsNet", "I-DeferredFinanceCostsNet",
    "B-DefinedBenefitPlanContributionsByEmployer", "I-DefinedBenefitPlanContributionsByEmployer",
    "B-DefinedContributionPlanCostRecognized", "I-DefinedContributionPlanCostRecognized",
    "B-Depreciation", "I-Depreciation",
    "B-DerivativeFixedInterestRate", "I-DerivativeFixedInterestRate",
    "B-DerivativeNotionalAmount", "I-DerivativeNotionalAmount",
    "B-DisposalGroupIncludingDiscontinuedOperationConsideration", "I-DisposalGroupIncludingDiscontinuedOperationConsideration",
    "B-EffectiveIncomeTaxRateContinuingOperations", "I-EffectiveIncomeTaxRateContinuingOperations",
    "B-EffectiveIncomeTaxRateReconciliationAtFederalStatutoryIncomeTaxRate", "I-EffectiveIncomeTaxRateReconciliationAtFederalStatutoryIncomeTaxRate",
    "B-EmployeeServiceShareBasedCompensationNonvestedAwardsTotalCompensationCostNotYetRecognized", "I-EmployeeServiceShareBasedCompensationNonvestedAwardsTotalCompensationCostNotYetRecognized",
    "B-EmployeeServiceShareBasedCompensationNonvestedAwardsTotalCompensationCostNotYetRecognizedPeriodForRecognition1", "I-EmployeeServiceShareBasedCompensationNonvestedAwardsTotalCompensationCostNotYetRecognizedPeriodForRecognition1",
    "B-EmployeeServiceShareBasedCompensationTaxBenefitFromCompensationExpense", "I-EmployeeServiceShareBasedCompensationTaxBenefitFromCompensationExpense",
    "B-EntityNumberOfEmployees", "I-EntityNumberOfEmployees",
    "B-EquityMethodInvestmentOwnershipPercentage", "I-EquityMethodInvestmentOwnershipPercentage",
    "B-EquityMethodInvestments", "I-EquityMethodInvestments",
    "B-FinanceLeaseRightOfUseAsset", "I-FinanceLeaseRightOfUseAsset",
    "B-FinanceLeaseLiability", "I-FinanceLeaseLiability",
    "B-FiniteLivedIntangibleAssetUsefulLife", "I-FiniteLivedIntangibleAssetUsefulLife",
    "B-GainLossOnSaleOfBusiness", "I-GainLossOnSaleOfBusiness",
    "B-Goodwill", "I-Goodwill",
    "B-GoodwillImpairmentLoss", "I-GoodwillImpairmentLoss",
    "B-GuaranteeObligationsMaximumExposure", "I-GuaranteeObligationsMaximumExposure",
    "B-IncomeLossFromEquityMethodInvestments", "I-IncomeLossFromEquityMethodInvestments",
    "B-IncomeTaxExpenseBenefit", "I-IncomeTaxExpenseBenefit",
    "B-InterestExpense", "I-InterestExpense",
    "B-InterestExpenseDebt", "I-InterestExpenseDebt",
    "B-InterestPaidNet", "I-InterestPaidNet",
    "B-InventoryWriteDown", "I-InventoryWriteDown",
    "B-LeaseAndRentalExpense", "I-LeaseAndRentalExpense",
    "B-LesseeOperatingLeaseLiabilityPaymentsDue", "I-LesseeOperatingLeaseLiabilityPaymentsDue",
    "B-LesseeOperatingLeaseTermOfContract", "I-LesseeOperatingLeaseTermOfContract",
    "B-LettersOfCreditOutstandingAmount", "I-LettersOfCreditOutstandingAmount",
    "B-LineOfCredit", "I-LineOfCredit",
    "B-LineOfCreditFacilityCommitmentFeePercentage", "I-LineOfCreditFacilityCommitmentFeePercentage",
    "B-LineOfCreditFacilityMaximumBorrowingCapacity", "I-LineOfCreditFacilityMaximumBorrowingCapacity",
    "B-LineOfCreditFacilityRemainingBorrowingCapacity", "I-LineOfCreditFacilityRemainingBorrowingCapacity",
    "B-LongTermDebt", "I-LongTermDebt",
    "B-LongTermDebtFairValue", "I-LongTermDebtFairValue",
    "B-LossContingencyAccrualAtCarryingValue", "I-LossContingencyAccrualAtCarryingValue",
    "B-LossContingencyDamagesSoughtValue", "I-LossContingencyDamagesSoughtValue",
    "B-LossContingencyEstimateOfPossibleLoss", "I-LossContingencyEstimateOfPossibleLoss",
    "B-MinorityInterestOwnershipPercentageByParent", "I-MinorityInterestOwnershipPercentageByParent",
    "B-NumberOfOperatingSegments", "I-NumberOfOperatingSegments",
    "B-NumberOfRealEstateProperties", "I-NumberOfRealEstateProperties",
    "B-NumberOfReportableSegments", "I-NumberOfReportableSegments",
    "B-OperatingLeaseCost", "I-OperatingLeaseCost",
    "B-OperatingLeaseLiability", "I-OperatingLeaseLiability",
    "B-OperatingLeasePayments", "I-OperatingLeasePayments",
    "B-OperatingLeaseRightOfUseAsset", "I-OperatingLeaseRightOfUseAsset",
    "B-OperatingLeaseWeightedAverageDiscountRatePercent", "I-OperatingLeaseWeightedAverageDiscountRatePercent",
    "B-OperatingLeaseWeightedAverageRemainingLeaseTerm1", "I-OperatingLeaseWeightedAverageRemainingLeaseTerm1",
    "B-OperatingLeasesRentExpenseNet", "I-OperatingLeasesRentExpenseNet",
    "B-PaymentsToAcquireBusinessesNetOfCashAcquired", "I-PaymentsToAcquireBusinessesNetOfCashAcquired",
    "B-PaymentsToAcquirePropertyPlantAndEquipment", "I-PaymentsToAcquirePropertyPlantAndEquipment",
    "B-ProceedsFromIssuanceOfCommonStock", "I-ProceedsFromIssuanceOfCommonStock",
    "B-ProceedsFromIssuanceOfDebt", "I-ProceedsFromIssuanceOfDebt",
    "B-ProceedsFromSaleOfPropertyPlantAndEquipment", "I-ProceedsFromSaleOfPropertyPlantAndEquipment",
    "B-PropertyPlantAndEquipmentUsefulLife", "I-PropertyPlantAndEquipmentUsefulLife",
    "B-PublicUtilitiesRequestedRateIncreaseDecreaseAmount", "I-PublicUtilitiesRequestedRateIncreaseDecreaseAmount",
    "B-RelatedPartyTransactionAmountsOfTransaction", "I-RelatedPartyTransactionAmountsOfTransaction",
    "B-RepaymentsOfDebt", "I-RepaymentsOfDebt",
    "B-RestructuringAndRelatedCostExpectedCost1", "I-RestructuringAndRelatedCostExpectedCost1",
    "B-RestructuringCharges", "I-RestructuringCharges",
    "B-RevenueFromContractWithCustomerExcludingAssessedTax", "I-RevenueFromContractWithCustomerExcludingAssessedTax",
    "B-RevenueFromContractWithCustomerIncludingAssessedTax", "I-RevenueFromContractWithCustomerIncludingAssessedTax",
    "B-RevenueRemainingPerformanceObligation", "I-RevenueRemainingPerformanceObligation",
    "B-Revenues", "I-Revenues",
    "B-SaleLeasebackTransactionGainLossNet", "I-SaleLeasebackTransactionGainLossNet",
    "B-ShareBasedCompensation", "I-ShareBasedCompensation",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardAwardVestingPeriod1", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardAwardVestingPeriod1",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsGrantsInPeriod", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsGrantsInPeriod",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsGrantsInPeriodWeightedAverageGrantDateFairValue", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsGrantsInPeriodWeightedAverageGrantDateFairValue",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsNonvestedNumber", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsNonvestedNumber",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsVestedInPeriodTotalFairValue", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsVestedInPeriodTotalFairValue",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardNumberOfSharesAuthorized", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardNumberOfSharesAuthorized",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardNumberOfSharesAvailableForGrant", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardNumberOfSharesAvailableForGrant",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsExercisesInPeriodTotalIntrinsicValue", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsExercisesInPeriodTotalIntrinsicValue",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsGrantsInPeriodGross", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsGrantsInPeriodGross",
    "B-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsGrantsInPeriodWeightedAverageGrantDateFairValue", "I-ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsGrantsInPeriodWeightedAverageGrantDateFairValue",
    "B-SharePrice", "I-SharePrice",
    "B-SharebasedCompensationArrangementBySharebasedPaymentAwardExpirationPeriod", "I-SharebasedCompensationArrangementBySharebasedPaymentAwardExpirationPeriod",
    "B-StockIssuedDuringPeriodSharesShareBasedCompensation", "I-StockIssuedDuringPeriodSharesShareBasedCompensation",
    "B-StockRepurchaseProgramAuthorizedAmount1", "I-StockRepurchaseProgramAuthorizedAmount1",
    "B-StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1", "I-StockRepurchaseProgramRemainingAuthorizedRepurchaseAmount1",
    "B-StockRepurchasedAndRetiredDuringPeriodShares", "I-StockRepurchasedAndRetiredDuringPeriodShares",
    "B-StockRepurchasedDuringPeriodShares", "I-StockRepurchasedDuringPeriodShares",
    "B-SupplementalInformationForPropertyCasualtyInsuranceUnderwritersPriorYearClaimsAndClaimsAdjustmentExpense", "I-SupplementalInformationForPropertyCasualtyInsuranceUnderwritersPriorYearClaimsAndClaimsAdjustmentExpense",
    "B-TreasuryStockAcquiredAverageCostPerShare", "I-TreasuryStockAcquiredAverageCostPerShare",
    "B-TreasuryStockSharesAcquired", "I-TreasuryStockSharesAcquired",
    "B-TreasuryStockValueAcquiredCostMethod", "I-TreasuryStockValueAcquiredCostMethod",
    "B-UnrecognizedTaxBenefits", "I-UnrecognizedTaxBenefits",
    "B-UnrecognizedTaxBenefitsThatWouldImpactEffectiveTaxRate", "I-UnrecognizedTaxBenefitsThatWouldImpactEffectiveTaxRate",
]


TAG_NAMES_STR = ", ".join([f"{i}={TAG_NAMES[i]}" for i in range(len(TAG_NAMES))])


def load_finer139(train_size=200, val_size=50, test_size=500, seed=42):
    print("Loading Finer-139 dataset from HuggingFace...")
    ds = load_dataset("nlpaueb/finer-139", "default", revision="refs/convert/parquet")

    random.seed(seed)

    train_indices = random.sample(range(len(ds["train"])), min(train_size * 3, len(ds["train"])))
    val_indices = random.sample(range(len(ds["validation"])), min(val_size * 3, len(ds["validation"])))
    test_indices = random.sample(range(len(ds["test"])), min(test_size * 3, len(ds["test"])))

    def convert_to_dspy(split, indices, max_count):
        examples = []
        for idx in indices:
            if len(examples) >= max_count:
                break
            row = split[idx]
            tokens = row["tokens"]
            ner_tags = row["ner_tags"]

            if all(t == 0 for t in ner_tags):
                continue

            examples.append(
                dspy.Example(
                    tokens=tokens,
                    text=" ".join(tokens),
                    tag_names=TAG_NAMES_STR,
                    gold_tags=list(ner_tags),
                ).with_inputs("tokens", "text", "tag_names")
            )
        return examples

    train_set = convert_to_dspy(ds["train"], train_indices, train_size)
    val_set = convert_to_dspy(ds["validation"], val_indices, val_size)
    test_set = convert_to_dspy(ds["test"], test_indices, test_size)

    print(f"Loaded - Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")
    return train_set, val_set, test_set


class FinancialNER(dspy.Signature):
    """You are tagging tokens from SEC filings with NER labels.
    Output a Python list of integers, one tag ID per token, matching input length exactly."""

    tokens: list[str] = dspy.InputField(desc="List of tokens to tag")
    text: str = dspy.InputField(desc="SEC filing sentence text")
    tag_names: str = dspy.InputField(desc="Tag ID to name mapping")
    tags: list[int] = dspy.OutputField(desc="List of integer tag IDs, same length as tokens. Example: [0, 1, 2, 0]")


def exact_match(gold: list[int], pred: list[int]) -> int:
    if len(gold) != len(pred):
        return 0
    return 1 if gold == pred else 0


def safe_parse_tags(pred, expected_length):
    if not hasattr(pred, 'tags'):
        return []
    tags = pred.tags
    if isinstance(tags, str):
        try:
            import ast
            tags = ast.literal_eval(tags)
        except Exception:
            return []
    if not isinstance(tags, list):
        return []
    if len(tags) != expected_length:
        return []
    try:
        return [int(t) for t in tags]
    except Exception:
        return []


def metric_fn(example, pred, trace=None, pred_name=None, pred_trace=None):
    gold = example.gold_tags
    pred_tags = safe_parse_tags(pred, len(gold))
    return exact_match(gold, pred_tags)


def evaluate(program, dataset):
    matches = []
    for example in tqdm(dataset, desc="Evaluating"):
        try:
            pred = program(tokens=example.tokens, text=example.text, tag_names=TAG_NAMES_STR)
            pred_tags = safe_parse_tags(pred, len(example.gold_tags))
            matches.append(exact_match(example.gold_tags, pred_tags))
        except Exception as e:
            print(f"Error: {e}")
            matches.append(0)
    return sum(matches) / len(matches) if matches else 0


def main():
    if not OPENROUTER_API_KEY:
        print("ERROR: Set OPENROUTER_API_KEY environment variable")
        print("  export OPENROUTER_API_KEY='your-key-here'")
        return
    if not ANTHROPIC_API_KEY:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        return

    print("Configuring LMs...")

    import litellm
    litellm.drop_params = True

    os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY

    task_lm = dspy.LM(
        "openrouter/deepseek/deepseek-chat-v3.1",
        temperature=0.7,
        max_tokens=4096,
    )

    dspy.configure(lm=task_lm, cache=False)

    train_set, val_set, test_set = load_finer139(
        train_size=200,
        val_size=50,
        test_size=500,
    )

    program = dspy.ChainOfThought(FinancialNER)

    print("\n=== Debug: Testing single example ===")
    example = test_set[0]
    print(f"Tokens: {example.tokens[:10]}...")
    print(f"Gold tags: {example.gold_tags[:10]}...")
    print(f"Expected length: {len(example.tokens)}")
    try:
        pred = program(tokens=example.tokens, text=example.text, tag_names=TAG_NAMES_STR)
        print(f"Pred object: {pred}")
        print(f"Has tags attr: {hasattr(pred, 'tags')}")
        if hasattr(pred, 'tags'):
            print(f"Tags type: {type(pred.tags)}")
            print(f"Tags value: {pred.tags[:10] if isinstance(pred.tags, list) else pred.tags}")
            print(f"Tags length: {len(pred.tags) if isinstance(pred.tags, list) else 'N/A'}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Baseline Evaluation (no optimization) ===")
    print("Evaluating on 50 test samples...")
    baseline_acc = evaluate(program, test_set[:50])
    print(f"Baseline Accuracy: {baseline_acc:.4f}")

    print("\n=== Running GEPA Optimization ===")
    print(f"Train examples: {len(train_set)}")
    print(f"Val examples: {len(val_set)}")
    print("This may take a while...")

    os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_API_KEY
    reflection_lm = dspy.LM(
        "anthropic/claude-opus-4-5-20251101",
        temperature=1.0,
        max_tokens=16000,
    )

    optimizer = GEPA(
        metric=metric_fn,
        auto="medium",
        reflection_lm=reflection_lm,
        num_threads=16,
        track_stats=True,
        skip_perfect_score=True,
    )

    optimized_program = optimizer.compile(
        program,
        trainset=train_set,
        valset=val_set,
    )

    print("\n=== Final Evaluation ===")
    print(f"Evaluating on {len(test_set)} test samples...")
    final_acc = evaluate(optimized_program, test_set)

    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Baseline Accuracy: {baseline_acc:.4f}")
    print(f"Optimized Accuracy: {final_acc:.4f}")
    print(f"Improvement: {final_acc - baseline_acc:+.4f}")
    print("=" * 50)

    optimized_program.save("optimized_finer139.json")
    print("\nSaved to: optimized_finer139.json")


if __name__ == "__main__":
    main()
