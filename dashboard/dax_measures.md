# Power BI DAX Measures Reference Guide

These DAX formulas are pre-built for the **Bank Customer Churn & Retention Executive Dashboard**.

---

## 1. Core Volume & Churn KPI Measures

### Total Customers
```dax
Total Customers = 
COUNTROWS('analytics_customer_churn')
```

### Churned Customers
```dax
Churned Customers = 
CALCULATE(
    COUNTROWS('analytics_customer_churn'),
    'analytics_customer_churn'[churn] = 1
)
```

### Active Customers Retained
```dax
Retained Customers = 
CALCULATE(
    COUNTROWS('analytics_customer_churn'),
    'analytics_customer_churn'[churn] = 0
)
```

### Churn Rate %
```dax
Churn Rate % = 
DIVIDE([Churned Customers], [Total Customers], 0)
```

### Retention Rate %
```dax
Retention Rate % = 
1 - [Churn Rate %]
```

---

## 2. Financial & Revenue at Risk Measures

### Total Deposit Base ($)
```dax
Total Deposit Base = 
SUM('analytics_customer_churn'[balance])
```

### Balance at Risk ($)
```dax
Balance at Risk = 
CALCULATE(
    SUM('analytics_customer_churn'[balance]),
    'analytics_customer_churn'[churn] = 1
)
```

### Balance at Risk %
```dax
Balance at Risk % = 
DIVIDE([Balance at Risk], [Total Deposit Base], 0)
```

### Annual Revenue at Risk ($)
```dax
Annual Revenue at Risk = 
CALCULATE(
    SUM('analytics_customer_churn'[estimated_annual_revenue]),
    'analytics_customer_churn'[churn] = 1
)
```

### Customer Lifetime Value (CLV) Lost ($)
```dax
CLV Lost = 
CALCULATE(
    SUM('analytics_customer_churn'[estimated_clv]),
    'analytics_customer_churn'[churn] = 1
)
```

---

## 3. Advanced Analytical & Uplift Measures

### Retention Uplift Potential ($)
*Quantifies the revenue saved if proactive retention intervention lowers churn rate by a target percentage (e.g., 15% relative reduction):*
```dax
Retention Uplift Potential (15%) = 
[Annual Revenue at Risk] * 0.15
```

### Inactive Churn Penalty Ratio
*Measures how many times more likely an inactive member is to churn compared to an active member:*
```dax
Inactive Churn Penalty Ratio = 
VAR ActiveChurnRate = 
    CALCULATE([Churn Rate %], 'analytics_customer_churn'[is_active_member] = 1)
VAR InactiveChurnRate = 
    CALCULATE([Churn Rate %], 'analytics_customer_churn'[is_active_member] = 0)
RETURN
    DIVIDE(InactiveChurnRate, ActiveChurnRate, 0)
```

### High-Value at-Risk Customers Count
*Filters for high-balance accounts (balance > $100,000) that are inactive:*
```dax
High-Balance Inactive Vulnerable Count = 
CALCULATE(
    COUNTROWS('analytics_customer_churn'),
    'analytics_customer_churn'[balance] > 100000,
    'analytics_customer_churn'[is_active_member] = 0,
    'analytics_customer_churn'[churn] = 0
)
```

---

## 4. Power BI Dashboard Layout Specification

### Page 1: Executive Summary
- **KPI Cards**: `Total Customers`, `Churn Rate %`, `Total Balance at Risk ($)`, `Annual Revenue at Risk ($)`, `Retention Uplift ($)`.
- **Geographic Map / Bar Chart**: Churn Rate % & Balance Lost by Country (Germany, France, Spain).
- **Segment Matrix**: Churn Rate by Age Group and Credit Tier.
- **Top Slicers**: Geography, Gender, Credit Tier, Activity Status.

### Page 2: Operational Drill-Down & Retention
- **Product Bundling Curve**: Churn Rate vs Number of Products (1, 2, 3, 4).
- **Balance & Inactivity Matrix**: Churn Rate across Balance Tiers split by Active vs Inactive.
- **Tenure Cohort Retention Curve**: Churn Rate across Tenure (0-10 years).
- **Customer Watchlist Table**: Drill-through table with `Customer ID`, `Surname`, `Balance`, `Products`, `Estimated CLV`, and `Risk Status`.
